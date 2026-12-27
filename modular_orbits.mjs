/**
 * Exhaustive decision search for a modular row map beating 144 total
 * phase peaks on the 15 cyclic reads of 64 items. One fixed choice of
 * column and row axes, every affine change of output lane ownership.
 */
import assert from 'node:assert/strict'

function span(B) {
  let v=[0]
  for (const b of B) v=v.concat(v.map(z=>z^b))
  return v
}
const T=span([2,13,41,24,8,34])
const I=Array.from({length:64},(_,x)=>x)
const masks=Array.from({length:32},(_,a)=>Array.from({length:8},(_,p)=>
  (p*(1+2*(a>>3))+a)&7))
function reps(){
  const seen=new Set(),out=[]
  for(let a=1;a<64;a++)for(let b=a+1;b<64;b++)if((a^b)>b)for(let c=b+1;c<64;c++){
    if(Math.min(a^c,b^c,a^b^c)<c)continue
    let U=span([a,b,c])
    if(seen.has(U.slice().sort((x,y)=>x-y).join(',')))continue
    let phases=[],count=0
    for(let i=0;i<15;i++){
      const sig=U.slice().sort((x,y)=>x-y).join(',')
      if(!seen.has(sig))count++
      seen.add(sig)
      let used=new Set()
      for(let j of I)if(!used.has(j)){
        const coset=U.map(x=>x^j)
        phases.push(coset)
        coset.forEach(x=>used.add(x))
      }
      U=U.map(x=>T[x])
    }
    assert.equal(phases.length,120)
    out.push({basis:[a,b,c],phases,count})
  }
  assert.equal(seen.size,1395)
  return out
}

function search(phases,target){
  let lanes=Array.from({length:8},()=>[])
  phases.forEach((phase,i)=>phase.forEach(x=>lanes[x>>3].push(8*i+(x&7))))
  const look=lanes.map(L=>masks.map(M=>Uint16Array.from(L,z=>(z&~7)+M[z&7])))
  const bank=new Uint8Array(960),peak=new Uint8Array(120).fill(1)
  const undo=new Uint16Array(120),assignment=[]
  // Place rows in order of decreasing number of mutual constraints
  // with rows already assigned. This affects time only.
  let order=[0]
  while(order.length<8){
    let best=-1,pick
    for(let r=1;r<8;r++)if(!order.includes(r)){
      let val=0
      for(const c of lanes[r])for(const x of phases[c>>3])if(order.includes(x>>3))val++
      if(val>best){best=val;pick=r}
    }
    order.push(pick)
  }
  let answer=null,nodes=0,covered=0
  const factor=order.map((_,i)=>32**(7-i))
  function expand(i,score){
    const r=order[i]
    nodes++
    for(let a=0;a<(i?32:1);a++){
      const v=look[r][a]
      let j=0,cost=score
      while(j<v.length){
        let z=v[j++],k=z>>3
        if(++bank[z]>peak[k]){
          ++peak[k]
          undo[cost++]=k
          if(cost>=target)break
        }
      }
      if(cost>=target)covered+=factor[i]
      else{
        assignment[r]=a
        if(i===7){
          answer={cost,assignment:assignment.slice()}
          return true
        }
        if(expand(i+1,cost))return true
      }
      while(j>0)--bank[v[--j]]
      while(cost>score)--peak[undo[--cost]]
    }
    return false
  }
  expand(0,0)
  if(!answer)assert.equal(covered,32**7)
  return {answer,nodes,covered}
}

const test=reps()
let vertices=0,proved=0,covered=0
console.log('distinct orbits',test.length)
for(let {basis,phases,count} of test){
  let r=search(phases,24)
  if(r.answer){
    let sum=0
    for(let phase of phases){
      let pop=Array(8).fill(0)
      for (let x of phase)++pop[masks[r.answer.assignment[x>>3]][x&7]]
      sum+=Math.max(...pop)
    }
    assert.equal(sum,120+r.answer.cost)
    console.log(JSON.stringify({basis,...r.answer,sum}))
    break
  }
  vertices+=r.nodes
  proved+=count
  covered+=r.covered
}
console.log(JSON.stringify({vertices,proved,covered}))
assert.equal(proved,1395)
assert.equal(covered,97*32**7)
