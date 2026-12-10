import argparse,math,time,random,shutil
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig,get_peft_model
from transformers import Trainer,TrainingArguments,set_seed,TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig,GRPOTrainer
from common import *
from reward import arithmetic_reward

def safe_resume(trainer, folder):
    checkpoint=get_last_checkpoint(str(folder))
    if checkpoint and (Path(checkpoint)/'scaler.pt').exists() and getattr(trainer.accelerator,'scaler',None) is None:
        # A saved FP16 scaler cannot be restored into an accelerator without one.
        # Preserve checkpoints rather than silently ignoring the precision mismatch.
        raise RuntimeError(f'Incompatible scaler in {checkpoint}. Use the same GPU precision or back up this stage using the recovery cell; do not delete SFT results.')
    return checkpoint or None

def run(a):
    root=Path(a.output); root.mkdir(parents=True,exist_ok=True)
    config={k:v for k,v in vars(a).items() if k!='output'}
    config_path=root/'run_config.json'
    if config_path.exists(): assert json.loads(config_path.read_text())==config,'Use a new output directory for changed settings.'
    else: dump(config_path,config)
    train=read('train.csv'); val=read('validation.csv'); assert len(train)==1800 and len(val)==300
    set_seed(42)
    model,tok,bf=load_base()
    if not (root/'base.json').exists(): dump(root/'base.json',scores(predict(model,tok,val,a.trace)))
    # Match architecture comparisons at the same data, seed and optimization budget.
    ranks={k:2 for k in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']}
    if a.arch=='mlp':
        ranks.update({k:1 for k in ['q_proj','k_proj','v_proj','o_proj']})
    else: ranks['down_proj']=1
    cfg=LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,target_modules=list(ranks),rank_pattern=ranks,alpha_pattern={k:2*v for k,v in ranks.items()},lora_dropout=.05,bias='none')
    model=get_peft_model(model,cfg)
    for name,p in model.named_parameters():
        if p.requires_grad:
            assert 'lora_' in name; p.data=p.data.float()
    n=sum(p.numel() for p in model.parameters() if p.requires_grad); print('Trainable:',n); assert n==({'mlp':964608,'current':961536}[a.arch]) and n<=1_000_000
    model.config.use_cache=False; model.enable_input_require_grads()
    tok.padding_side='right'
    records=[]; lengths=[]; prompt_lengths=[]
    for r in train:
        prompt=tok.apply_chat_template(messages(r['expression'],a.trace),tokenize=True,add_generation_prompt=True)
        if a.trace:
            from traces import target
            text=target(r['expression'],r['answer'])
        else: text=f"FINAL: {r['answer']}"
        completion=tok(text,add_special_tokens=False)['input_ids']+[tok.eos_token_id]
        assert len(completion)<=128,(r['id'],len(completion))
        assert len(prompt)<=192,(r['id'],len(prompt))
        lengths.append(len(completion)); prompt_lengths.append(len(prompt))
        ids=prompt+completion
        record={'input_ids':ids,'labels':[-100]*len(prompt)+completion}
        records.extend([record]*(a.weak_weight if weak_pattern(r['expression']) else 1))
    print('Unique training questions:',len(train),'SFT exposures per epoch:',len(records),'Maximum target tokens:',max(lengths),'Maximum prompt tokens:',max(prompt_lengths),flush=True)
    dump(root/'target_audit.json',{'unique_train':len(train),'exposures':len(records),'max_target_tokens':max(lengths),'max_prompt_tokens':max(prompt_lengths)})
    def collate(batch):
        m=max(len(r['input_ids']) for r in batch); ids=[]; labels=[]; mask=[]
        for r in batch:
            k=m-len(r['input_ids']); ids.append(r['input_ids']+[tok.pad_token_id]*k); labels.append(r['labels']+[-100]*k); mask.append([1]*len(r['input_ids'])+[0]*k)
        return {k:torch.tensor(v) for k,v in [('input_ids',ids),('labels',labels),('attention_mask',mask)]}
    sdir=root/'sft'; gdir=root/'grpo'; sdir.mkdir(exist_ok=True); gdir.mkdir(exist_ok=True)
    epochs=a.epochs
    args=TrainingArguments(output_dir=str(sdir),num_train_epochs=epochs,per_device_train_batch_size=8,gradient_accumulation_steps=2,learning_rate=3e-4,warmup_ratio=.05,lr_scheduler_type='cosine',weight_decay=.01,fp16=not bf,bf16=bf,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},save_strategy='epoch',logging_steps=25,report_to='none',seed=42,remove_unused_columns=False)
    # Match original checkpoint selection schedule for 30 epochs.
    class SaveEvery(TrainerCallback):
        def on_epoch_end(self,args,state,control,**kwargs):
            e=round(state.epoch)
            control.should_save=(e in {2,4,8,12})
            if e>=12:
                control.should_save=True
                control.should_training_stop=True
            return control
    tr=Trainer(model=model,args=args,train_dataset=Dataset.from_list(records),data_collator=collate,callbacks=[SaveEvery()])
    if not (sdir/'done.json').exists():
        resume=safe_resume(tr,sdir)
        print('SFT resume:',resume,flush=True)
        start=time.monotonic(); torch.cuda.reset_peak_memory_stats(); tr.train(resume_from_checkpoint=resume)
        dump(sdir/'history.json',tr.state.log_history); dump(sdir/'done.json',{'seconds_this_session':time.monotonic()-start,'gpu':torch.cuda.get_device_name(),'parameters':n,'peak_gib_this_session':torch.cuda.max_memory_allocated()/2**30,'resumed_from':resume})
    del tr,model; release()
    def choose(folder):
        results=[]
        for p in sorted(folder.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1])):
            vp=p/'validation.json'
            if vp.exists():
                pred=json.loads(vp.read_text())
                assert [r['id'] for r in pred]==[r['id'] for r in val]
            else:
                b,t,_=load_base(); m=PeftModel.from_pretrained(b,str(p)); pred=predict(m,t,val,a.trace); dump(vp,pred); del m,b,t; release()
            sc=scores(pred); print(p.name,sc,flush=True); results.append({'checkpoint':str(p),**sc})
        assert results; dump(folder/'scores.json',results); return max(results,key=lambda x:x['all'])
    s=choose(sdir); b,tok,bf=load_base(); model=PeftModel.from_pretrained(b,s['checkpoint'],is_trainable=True)
    model.save_pretrained(sdir/'best_adapter'); tok.save_pretrained(sdir/'best_adapter')
    dump(sdir/'best.json',s)
    for p in model.parameters():
        if p.requires_grad: p.data=p.data.float()
    # Use training-only failures for sampling. Retain all original prompts.
    audit=root/'train_before_grpo.json'
    if audit.exists():
        pred=json.loads(audit.read_text()); assert [r['id'] for r in pred]==[r['id'] for r in train]
    else:
        pred=predict(model,tok,train,a.trace); dump(audit,pred)
    failed={r['id'] for r in pred if not r['correct']}; examples=[]
    for r in train:
        row={'prompt':messages(r['expression'],a.trace),'answer':int(r['answer'])}
        weight=3 if r['id'] in failed else 1
        examples.extend([row]*weight)
    random.Random(42).shuffle(examples)
    print('GRPO weighted training rows:',len(examples),'Failed training questions:',len(failed),flush=True)
    dump(root/'grpo_sampling.json',{'weighted_rows':len(examples),'failed':len(failed),'weak_pattern_extra':0,'failed_extra':2})
    model.config.use_cache=False; model.enable_input_require_grads(); diag=[]
    def reward(completions,answer,**kwargs):
        vals=arithmetic_reward(completions,answer,**kwargs)
        # Each contiguous group contains eight completions in this single-GPU run.
        for i in range(0,len(vals),8):
            v=vals[i:i+8]
            if len(v)==8: diag.append({'mean':sum(v)/8,'mixed':len(set(v))>1})
        return vals
    cfg=GRPOConfig(output_dir=str(gdir),max_steps=a.grpo_steps,per_device_train_batch_size=2,gradient_accumulation_steps=4,num_generations=8,max_prompt_length=192,max_completion_length=128,learning_rate=5e-6,temperature=1.0,top_p=1.0,top_k=None,beta=.0,loss_type='grpo',num_iterations=1,fp16=not bf,bf16=bf,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,save_strategy='steps',save_steps=100,report_to='none',remove_unused_columns=False,seed=42)
    tr=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs=reward,train_dataset=Dataset.from_list(examples))
    if not (gdir/'done.json').exists():
        resume=safe_resume(tr,gdir); print('GRPO resume:',resume,flush=True)
        start=time.monotonic(); torch.cuda.reset_peak_memory_stats(); tr.train(resume_from_checkpoint=resume); dump(gdir/'history.json',tr.state.log_history); dump(gdir/'groups.json',diag); dump(gdir/'done.json',{'seconds_this_session':time.monotonic()-start,'gpu':torch.cuda.get_device_name(),'parameters':n,'peak_gib_this_session':torch.cuda.max_memory_allocated()/2**30,'resumed_from':resume})
    del tr,model,b; release()
    g=choose(gdir); final=root/'final'; final.mkdir(exist_ok=True); b,tok,_=load_base(); m=PeftModel.from_pretrained(b,g['checkpoint']); m.save_pretrained(final/'adapter'); tok.save_pretrained(final/'adapter'); dump(final/'config.json',{'trace':a.trace,'max_new_tokens':128,'seed':42,'sft':s,'grpo':g,'parameters':n,'architecture':a.arch,'rank_pattern':ranks,'epochs':12,'planned_sft_epochs':a.epochs,'weak_weight':a.weak_weight,'grpo_steps':a.grpo_steps}); print('SFT',s,'GRPO',g)
    dump(final/'validation_predictions.json',json.loads((Path(g['checkpoint'])/'validation.json').read_text()))
    for f in ['common.py','baseline.py','reward.py','infer.py','train.py','traces.py','requirements.txt']: shutil.copy(f,final/f)
    import matplotlib.pyplot as plt
    for folder,key in [(sdir,'loss'),(gdir,'reward')]:
        hist=json.loads((folder/'history.json').read_text()); points=[(x['step'],x[key]) for x in hist if key in x and 'step' in x]
        if points:
            plt.figure(); plt.plot(*zip(*points)); plt.xlabel('Step'); plt.ylabel(key); plt.tight_layout(); plt.savefig(folder/(key+'.png')); plt.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--trace',action='store_true'); p.add_argument('--arch',choices=['mlp','current'],default='current'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--weak-weight',type=int,default=1); p.add_argument('--grpo-steps',type=int,default=600); a=p.parse_args(); assert a.epochs==30 and a.weak_weight>=1 and a.grpo_steps>=100 and a.grpo_steps%100==0; run(a)
