"""Lightweight CUDA Driver API experiment for the codimension-three layouts.

No compiler or external packages required. The installed NVIDIA driver JITs
the PTX below. Run without --measure first. We avoid modifying driver state
and turn off its disk compile cache for this process. NVIDIA GPUs only.
"""
from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import time

from bank_layout import h, loads, metrics, patterns, phases, swizzle

U32, U64, Ptr = C.c_uint32, C.c_uint64, C.c_void_p
BYTES = 4
THREADS = 256
SHIFT_GAP = 32
SEED = 12192026
METHODS = ("identity", "xor", "pad1", "pad4", "quadratic")
PACKED = sum(h(i) << (4*i) for i in range(8))
ROTATED = ((PACKED << 2) | (PACKED >> 30)) & 0xffffffff


def physical(method, x):
    row = x >> 5
    if method == "identity":
        return x
    if method == "quadratic":
        return swizzle(x)
    if method == "xor":
        return x ^ (row << 2)
    if method.startswith("pad"):
        return x + int(method[3:]) * row
    raise ValueError(method)


def transform_ptx(method):
    """Input and output %u are word offsets. %row, %tmp, %lut are temporary."""
    if method == "identity":
        return []
    lines = ["shr.u32 %row, %u, 5;"]
    if method == "xor":
        lines += ["shl.b32 %tmp, %row, 2;", "xor.b32 %u, %u, %tmp;"]
    elif method.startswith("pad"):
        lines += [f"mad.lo.u32 %u, %row, {int(method[3:])}, %u;"]
    elif method == "quadratic":
        lines += ["shl.b32 %tmp, %row, 2;",
                  "shf.r.wrap.b32 %tmp, %lut, %lut, %tmp;",
                  "lop3.b32 %u, %tmp, 28, %u, 0x6a;"]
    else:
        raise ValueError(method)
    return lines


def entry(accesses, method):
    """The 'fixed' entry is byte-for-byte identical for every fixed layout.

    Global input holds one row of 256 initialization offsets followed by
    one row per load phase. In the fixed case all are physical byte offsets.
    In the moving case the loads use logical word offsets and compute the
    address inside the timed loop. The initial store uses a physical offset
    for all kernels. Every block has its own 2 KiB shared allocation in
    every case to make shared allocation identical, even with padding.
    """
    name = f"tile{accesses}_{method}"
    lines = [
        f".visible .entry {name}(",
        ".param .u64 indices, .param .u64 output, .param .u32 repeats) {",
        ".reg .pred %more;",
        ".reg .b64 %idx, %out, %ptr;",
        ".reg .b32 %lane, %block, %loops, %iter, %u, %v, %shift, %row, %tmp, %lut;",
        ".reg .b32 %sum<4>;",
        f".reg .b32 %a<{accesses}>, %x<{accesses}>;",
        ".shared .align 16 .b32 tile[512];",
        "ld.param.u64 %idx, [indices];",
        "ld.param.u64 %out, [output];",
        "ld.param.u32 %loops, [repeats];",
        "mov.u32 %lane, %tid.x;",
        "mov.u32 %block, %ctaid.x;",
        "mul.wide.u32 %ptr, %lane, 4;",
        "add.u64 %ptr, %ptr, %idx;",
        "ld.global.u32 %u, [%ptr];",
    ]
    for i in range(accesses):
        lines.append(f"ld.global.u32 %a{i}, [%ptr+{1024*(i+1)}];")
    lines += [
        "add.u32 %v, %lane, 1;",
        "mul.lo.u32 %tmp, %v, %v;",
        "mul.lo.u32 %v, %tmp, %v;",
        "st.shared.u32 [tile+%u], %v;",
        "bar.sync 0;",
        "mov.u32 %iter, 0;",
        f"mov.u32 %lut, 0x{ROTATED:08x};",
    ]
    lines += [f"mov.u32 %sum{j}, 0;" for j in range(4)]
    lines += ["LOOP:"]
    if method != "fixed":
        lines += ["and.b32 %shift, %iter, 7;", "shl.b32 %shift, %shift, 5;"]
    for i in range(accesses):
        if method == "fixed":
            addr = f"%a{i}"
        else:
            lines += [f"xor.b32 %u, %a{i}, %shift;"]
            lines += transform_ptx(method)
            lines += ["shl.b32 %u, %u, 2;"]
            addr = "%u"
        lines.append(f"ld.volatile.shared.u32 %x{i}, [tile+{addr}];")
    for i in range(accesses):
        j = i % 4
        lines += [f"add.u32 %sum{j}, %sum{j}, %x{i};"]
    lines += ["add.u32 %iter, %iter, 1;", "setp.lt.u32 %more, %iter, %loops;",
              "@%more bra LOOP;",
              "mad.lo.u32 %u, %block, 256, %lane;",
              "mul.wide.u32 %ptr, %u, 16;", "add.u64 %ptr, %ptr, %out;"]
    lines += [f"st.global.u32 [%ptr+{4*j}], %sum{j};" for j in range(4)]
    lines += ["ret;", "}"]
    # PTX uses symbol+constant or register+constant. Make the shared base
    # explicit before combining the address register.
    code = "\n".join(lines)
    code = code.replace(".reg .pred %more;", ".reg .pred %more;\n.reg .b32 %base, %addr;")
    code = code.replace("st.shared.u32 [tile+%u], %v;",
                        "mov.u32 %base, tile;\nadd.u32 %addr, %base, %u;\nst.shared.u32 [%addr], %v;")
    for i in range(accesses):
        addr = f"%a{i}" if method == "fixed" else "%u"
        code = code.replace(f"ld.volatile.shared.u32 %x{i}, [tile+{addr}];",
                            f"add.u32 %addr, %base, {addr};\nld.volatile.shared.u32 %x{i}, [%addr];")
    return name, code


def program(sizes):
    text = [".version 7.0", ".target sm_75", ".address_size 64"]
    for count in sorted(set(sizes)):
        for method in ("fixed", *METHODS):
            text.append(entry(count,method)[1])
    return "\n\n".join(text)


def logical_rows(family):
    return [[x for warp in phases(8,B) for x in warp] for B in family]


def tables(rows, method, moving):
    values = [BYTES * physical(method, x) for x in range(256)]
    for row in rows:
        values += row if moving else [BYTES*physical(method, x) for x in row]
    return values


def reference(rows, moving, loops):
    # Independent values for all 256 lanes, all four accumulators.
    out = [0]*1024
    for shift in range(8):
        count = (loops+7-shift)//8
        if count <= 0:
            continue
        delta = shift*SHIFT_GAP if moving else 0
        for p, row in enumerate(rows):
            for lane, logical in enumerate(row):
                out[4*lane+(p%4)] += count*((logical ^ delta)+1)**3
    return [a & 0xffffffff for a in out]


def probe():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    fields = "name,driver_version,utilization.gpu,temperature.gpu,power.draw,clocks.sm"
    try:
        return subprocess.check_output([exe,"--query-gpu="+fields,"--format=csv"],
                                       timeout=8, text=True).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


class Driver:
    def __init__(self):
        os.environ["CUDA_CACHE_DISABLE"] = "1"
        self.lib = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        self.dev = C.c_int()
        self.call("cuDeviceGet", C.byref(self.dev), 0)
        self.ctx, self.mod, self.start, self.stop = Ptr(),Ptr(),Ptr(),Ptr()
        self.call("cuCtxCreate_v2",C.byref(self.ctx),0,self.dev)
        self.call("cuEventCreate",C.byref(self.start),0)
        self.call("cuEventCreate",C.byref(self.stop),0)
        self.allocations = []

    def call(self,name,*args):
        rc = getattr(self.lib,name)(*args)
        if rc:
            msg=C.c_char_p()
            self.lib.cuGetErrorString(rc,C.byref(msg))
            raise RuntimeError(f"{name}: CUDA {rc} {msg.value!r}")

    def prop(self,k):
        out=C.c_int()
        self.call("cuDeviceGetAttribute",C.byref(out),k,self.dev)
        return out.value

    def alloc(self,size):
        ptr=U64()
        self.call("cuMemAlloc_v2",C.byref(ptr),C.c_size_t(size))
        self.allocations.append(ptr)
        return ptr

    def upload(self,a):
        buf=(U32*len(a))(*a)
        p=self.alloc(C.sizeof(buf))
        self.call("cuMemcpyHtoD_v2",p,buf,C.c_size_t(C.sizeof(buf)))
        return p

    def build(self,text):
        log=C.create_string_buffer(16384)
        options=(C.c_int*2)(5,6)  # CU_JIT_ERROR_LOG_BUFFER, BUFFER_SIZE_BYTES
        vals=(Ptr*2)(C.addressof(log),len(log))
        try:
            self.call("cuModuleLoadDataEx",C.byref(self.mod),C.c_char_p(text.encode()),
                      2,options,vals)
        except RuntimeError as error:
            raise RuntimeError(log.value.decode(errors="replace")) from error

    def func(self,name):
        f=Ptr()
        self.call("cuModuleGetFunction",C.byref(f),self.mod,name.encode())
        props={}
        for key,k in [("static_shared_bytes",1),("local_bytes",3),("registers",4)]:
            val=C.c_int()
            self.call("cuFuncGetAttribute",C.byref(val),k,f)
            props[key]=val.value
        return f,props

    def launch(self,fun,inp,out,repeats,blocks):
        reps=U32(repeats)
        args=(Ptr*3)(*[C.addressof(v) for v in (inp,out,reps)])
        self.call("cuEventRecord",self.start,None)
        self.call("cuLaunchKernel",fun,blocks,1,1,THREADS,1,1,0,None,args,None)
        self.call("cuEventRecord",self.stop,None)
        self.call("cuEventSynchronize",self.stop)
        elapsed=C.c_float()
        self.call("cuEventElapsedTime",C.byref(elapsed),self.start,self.stop)
        return elapsed.value*1000.0

    def verify(self,out,expected,blocks):
        buf=(U32*(len(expected)*blocks))()
        self.call("cuMemcpyDtoH_v2",buf,out,C.c_size_t(C.sizeof(buf)))
        for i,a in enumerate(buf):
            if a!=expected[i%len(expected)]:
                raise AssertionError(f"index {i} got {a} expected {expected[i%len(expected)]}")

    def close(self):
        for p in self.allocations:
            self.call("cuMemFree_v2",p)
        for ev in (self.start,self.stop):
            self.call("cuEventDestroy_v2",ev)
        if self.mod.value:
            self.call("cuModuleUnload",self.mod)
        self.call("cuCtxDestroy_v2",self.ctx)


def run(args):
    rng=random.Random(SEED)
    families={name:patterns(name,5) for name in args.families}
    rows={name:logical_rows(family) for name,family in families.items()}
    code=program([len(f) for f in families.values()])
    if args.ptx:
        args.ptx.write_text(code,encoding="utf8")
    count=args.rounds if args.measure else 0
    report=dict(utc=datetime.now(timezone.utc).isoformat(),before=probe(),seed=SEED,
                rounds=count,events_us=0,cases={})
    d=Driver()
    try:
        blocks=8*d.prop(16)
        report.update(sm=d.prop(75)*10+d.prop(76),blocks=blocks,threads=THREADS)
        d.build(code)
        out=d.alloc(4096*blocks)
        configs={}
        total=0
        for family,P in families.items():
            loop_count=768 if len(P)<=6 else 320
            for moving in (False,True):
                mode="moving" if moving else "fixed"
                key=family+"/"+mode
                configs[key]={}
                report["cases"][key]=dict(loops=loop_count,accesses=len(P),variants={})
                obj=report["cases"][key]["variants"]
                expected={r:reference(rows[family],moving,r) for r in [13,loop_count]}
                for method in METHODS:
                    name=entry(len(P),method if moving else "fixed")[0]
                    kernel,props=d.func(name)
                    table=d.upload(tables(rows[family],method,moving))
                    configs[key][method]=(kernel,table,out,loop_count,blocks)
                    obj[method]=dict(ptx=name,attributes=props,
                        model=metrics(8,P,[physical(method,i) for i in range(256)]),us=[])
                    for reps, ref in expected.items():
                        total+=d.launch(kernel,table,out,reps,2)
                        d.verify(out,ref,2)
        report["verified_variants"]=sum(len(v) for v in configs.values())
        if count:
            # Interleave each within-case comparison in randomized method order.
            for i in range(count+2):
                jobs=list(configs)
                rng.shuffle(jobs)
                for key in jobs:
                    order=list(METHODS);rng.shuffle(order)
                    for method in order:
                        us=d.launch(*configs[key][method])
                        total+=us
                        if i>=2:
                            report["cases"][key]["variants"][method]["us"].append(us)
                    if total>2_000_000:
                        raise RuntimeError("two-second cumulative CUDA event budget exceeded")
                time.sleep(.015)
            for key,case in report["cases"].items():
                V=case["variants"]
                base=V["identity"]["us"]
                for method,x in V.items():
                    x["median_us"]=median(x["us"])
                    ratio=[u/v for u,v in zip(base,x["us"])]
                    x["median_ratio"]=median(ratio)
                    x["wins"]=sum(r>1 for r in ratio)
        report["events_us"]=total
    finally:
        d.close()
    report["after"]=probe()
    print("validated",report["verified_variants"],"variants; cumulative event time",
          round(report["events_us"]/1000,2),"ms")
    print(report["before"]);print(report["after"])
    if count:
        for key,case in report["cases"].items():
            print(key, {k:round(v["median_ratio"],3) for k,v in case["variants"].items()})
    if args.json:
        args.json.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families",nargs="+",choices=["six","balanced","control"],
                        default=["six","balanced","control"])
    parser.add_argument("--measure",action="store_true",help="also measure short CUDA event intervals")
    parser.add_argument("--rounds",type=int,choices=range(5,42),default=21)
    parser.add_argument("--ptx",type=Path,help="save generated PTX")
    parser.add_argument("--json",type=Path,help="save metadata and raw measurements")
    run(parser.parse_args())
