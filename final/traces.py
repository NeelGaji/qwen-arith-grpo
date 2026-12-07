# Training-only target construction. Never imported by inference.
import ast

def digits(n): return list(map(int,str(n)[::-1]))
def operation(a,b,op):
    x,y=digits(a),digits(b); c=0; ds=[]; terms=[]
    if op=='*':
        for k in range(len(x)+len(y)-1):
            s=c+sum(u*v for i,u in enumerate(x) for j,v in enumerate(y) if i+j==k)
            d,c=s%10,s//10; ds.append(d); terms.append(f'{d},{c}')
        while c: ds.append(c%10); c//=10
        n=a*b
    else:
        assert op=='+' or a>=b
        for k in range(max(len(x),len(y))):
            u=x[k] if k<len(x) else 0; v=y[k] if k<len(y) else 0
            s=u+v+c if op=='+' else u-v-c
            d=s%10; c=s//10 if op=='+' else int(s<0)
            ds.append(d); terms.append(f'{d},{c}')
        if op=='+' and c: ds.append(c)
        n=a+b if op=='+' else a-b
    assert int(''.join(map(str,ds[::-1])))==n
    return n,f'{a}{op}{b}: '+ ' '.join(terms)+f' -> {n}'

def target(expr,answer):
    lines=[]
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value)==int and node.value>=0: return node.value
        assert isinstance(node,ast.BinOp)
        op={ast.Add:'+',ast.Sub:'-',ast.Mult:'*'}[type(node.op)]
        a,b=visit(node.left),visit(node.right); n,line=operation(a,b,op); lines.append(line); return n
    n=visit(ast.parse(expr,mode='eval').body); assert n==int(answer)
    return '\n'.join(lines+[f'FINAL: {n}'])
