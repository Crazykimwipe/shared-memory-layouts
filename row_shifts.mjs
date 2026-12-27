// Exact row-shift comparison on the vector tile. Per-row offsets are arbitrary.
// A global cyclic rotation changes no counts, so row zero may be fixed at 0.
import assert from 'node:assert/strict'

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

const example=[[1,2,4],[1,18,38],[2,9,37],[3,29,37],[13,23,36],[15,22,36]]
const families={six:example,balanced:D.filter(T=>[1,7].includes(countBits(T.mask&254n))).map(T=>T.b)}
assert.equal(families.balanced.length,15)
function phases(bases) {
 let rows=[]
 for(let basis of bases){
   let seen=new Set()
   for(let i=0;i<64;i++)if(!seen.has(i)){
     let row=lin(basis).map(u=>u^i)
     rows.push(row);row.forEach(x=>seen.add(x))
   }
 }
 return rows
}
function evaluate(P,mode) {
 const R=P.length
 const radix=mode==='modular'?32:8
 const lanes=Array.from({length:8},()=>[])
 P.forEach((g,j)=>g.forEach(x=>lanes[x>>3].push([8*j,x&7])))
 const cnt=new Uint8Array(R*8),peak=new Uint8Array(R).fill(1)
 let best=0,profile=[],tried=0
 for(let row of P){
   let c=Array(8).fill(0)
   row.forEach(x=>c[x&7]++)
   best+=Math.max(...c)-1
 }
 const sizes=Array.from({length:8},(_,j)=>radix**(7-j))
 const offsetsByMask=Array.from({length:radix},(_,a)=>
     Array.from({length:8},(_,p)=>mode==='xor'?(p^a):((p*(1+2*(a>>3))+a)&7)))
 function visit(i,cost,offsets) {
   for(let a=0;a<(i?radix:1);a++){
      let changed=[],coords=[],score=cost
      for(let [j,p] of lanes[i]){
        let key=j+offsetsByMask[a][p],v=++cnt[key]
        coords.push(key)
        if(v>peak[j>>3]){changed.push(j>>3);++peak[j>>3];++score}
        if(score>best)break
      }
      if(score>best)tried+=sizes[i]
      else if(i===7){
        ++tried
        if(score<best){profile=[];best=score}
        profile.push([...offsets,a])
      }else visit(i+1,score,[...offsets,a])
      for(let k of coords)--cnt[k]
      for(let j of changed)--peak[j]
   }
 }
 visit(0,0,[])
 assert.equal(tried,radix**7)
 return {tried,mode,phase_sum:R+best,excess:best,optima:profile.length,first:profile[0]}
}
for(let [name,b] of Object.entries(families)){
 let P=phases(b)
 for(let mode of (process.argv.includes('--modular')?['modular']:['add','xor']))
   console.log(name,JSON.stringify(evaluate(P,mode)))
}
