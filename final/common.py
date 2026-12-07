import csv,json,torch
from pathlib import Path
from baseline import load_base
from reward import parse_answer,INVALID
from peft import PeftModel

def messages(expression,trace):
    instruction = ('Work from right to left by columns. For multiplication use digit products and carry; for subtraction use borrow. For compound expressions first evaluate the parenthesized or multiplication operation. For each operation write the expression, then digit,carry (or digit,borrow) pairs from right to left separated by spaces, then -> result. Keep working concise.' if trace else 'Use standard order of operations. Calculate the integer answer.')
    return [{'role':'user','content':f'Calculate {expression}. {instruction} End with a separate line FINAL: followed by the integer answer.'}]

def read(path):
    with open(path,newline='') as f: return list(csv.DictReader(f))

def predict(model,tok,rows,trace,batch=16):
    model.eval(); tok.padding_side='left'; out=[]
    for start in range(0,len(rows),batch):
        group=rows[start:start+batch]
        prompts=[tok.apply_chat_template(messages(r['expression'],trace),tokenize=False,add_generation_prompt=True) for r in group]
        x=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            y=model.generate(**x,do_sample=False,num_beams=1,max_new_tokens=128,use_cache=True,pad_token_id=tok.pad_token_id)
        for r,t in zip(group,tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)):
            out.append(dict(id=r['id'],prediction=parse_answer(t),completion=t,**({'correct':parse_answer(t)==int(r['answer']),'difficulty':r['difficulty'],'reference':int(r['answer'])} if 'answer' in r else {})))
    return out

def scores(out):
    return {k:sum(r['correct'] for r in out if k=='all' or r['difficulty']==k)/sum(1 for r in out if k=='all' or r['difficulty']==k) for k in ['all','easy','medium','hard']}

def dump(path,obj): Path(path).write_text(json.dumps(obj,indent=2))

def release():
    import gc
    gc.collect(); torch.cuda.empty_cache()
