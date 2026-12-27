const bi=v=>1n<<BigInt(v)
function lin(U) {let L=[0];for(let a of U)L.push(...L.map(x=>x^a));return [...new Set(L)]}
function quad(x) {return ((x>>1)&(x>>2)&1)|((x&1)&(x>>2))<<1|((x&1)&(x>>1))<<2}
function bank(x){return (x&7)^quad(x>>3)}
function planes(n=6,d=3){
 let out=[]
 const go=(b,X,min)=>{
   if(b.length===d){out.push({b,X,mask:X.slice(1).reduce((M,x)=>M|bi(x),0n)});return}
   for(let t=min;t<1<<n;t++){
     if(X.some(x=>(x^t)<t))continue
     go([...b,t],X.concat(X.map(x=>x^t)),1<<(32-Math.clz32(t)))
   }
 }
 go([],[0],1)
 return out
}
let S=0n
for(let p=1;p<64;p++)if(!Array.from({length:64},(_,x)=>x).some(x=>bank(x)===bank(x^p)))S|=bi(p)
let P=planes()
let D=P.filter(X=>(X.mask&~S)===0n)
const countBits=v=>v.toString(2).replaceAll('0','').length
D.forEach(T=>{T.block=P.reduce((m,X,i)=>T.mask&X.mask?m|bi(i):m,0n)})

let all=bi(P.length)-1n
function search(size,req0=true){
 let ctr=0,n=0,best=null
 let rec=(next,rem,mask,ids)=>{
  if(!rem){ctr++;if(mask===all){n++;if(!best)best=ids}return}
  for(let i=next;i<=D.length-rem;i++)rec(i+1,rem-1,mask|D[i].block,[...ids,i])
 }
 if(req0)rec(1,size-1,D[0].block,[0]);else rec(0,size,0n,[])
 return {size,ctr,n,best}
}

const example=[[1,2,4],[1,18,38],[2,9,37],[3,29,37],[13,23,36],[15,22,36]]
const assert=(cond)=>{if(!cond)throw Error('assertion failed')}
let U=example.map(b=>P.find(t=>t.b.join()==b.join()))
assert(U.reduce((m,u)=>m|u.mask,0n)===S)
let hist={}
for(let T of P){
 const c=U.map(t=>countBits(t.mask&T.mask))
 const score=c.reduce((a,b)=>a+b,0)
 hist[score]=(hist[score]||0)+1
}
assert(!hist[0])
console.log({planes:P.length,safe:D.length,differences:countBits(S),hist})
for(let m of [5,6])console.log(search(m,false))
// 8 warps of 32 lanes on 256 4-byte words.
// Each instruction covers the tile once. No same-address broadcasts.
for(let t of U){
 let basis=t.b.slice()
 for(let j=1;j<=32;j*=2)if(!lin(basis).includes(j))basis.push(j)
 const reps=lin(basis.slice(3))
 let seen=new Set(),max=Array(2).fill(0)
 for(let rep of reps){
   let groups=[Array(32).fill(0),Array(32).fill(0)]
   for(let lane=0;lane<32;++lane){
     let chunk=rep^t.X[lane>>2],off=lane&3,addr=(chunk<<2)|off
     seen.add(addr)
     ++groups[0][addr&31]
     ++groups[1][(bank(chunk)<<2)|off]
   }
   groups.forEach((counts,i)=>{max[i]=Math.max(max[i],...counts)})
 }
 assert(seen.size===256&&max[1]===1)
 console.log({basis,words:seen.size,maxBankLoadUnswizzled:max[0],maxBankLoadQuadratic:max[1]})
}
