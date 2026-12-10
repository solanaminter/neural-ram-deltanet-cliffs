"""Compiled register-machine & pointer-chasing bytecode benchmark.

Generates deterministic, seed-reproducible bytecode programs with instructions:
  - LOAD  dst, imm          : R[dst] <- imm (8-bit unsigned int 0..255)
  - STORE dst, src          : R[dst] <- R[src]
  - ADD   dst, src1, src2   : R[dst] <- (R[src1] + R[src2]) mod 256
  - XOR   dst, src1, src2   : R[dst] <- R[src1] ^ R[src2]
  - CMP   dst, src1, src2   : R[dst] <- 1 if R[src1] > R[src2] else 0
  - JMP   cond, offset      : if R[cond] == 0, skip next instruction
  - DEREF dst, ptr_reg      : R[dst] <- R[R[ptr_reg] mod N]  (pointer chase)

Provides:
  1. Exact register-machine trace generation for Neural RAM associative probes
     (variable live-register count N=4..160, program length L up to 512).
  2. Tokenized sequence datasets for end-to-end trained PyTorch sequence models
     (Gated DeltaNet, GLA/Mamba SSM, Softmax KV-Cache).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch


OPCODES = ["LOAD", "STORE", "ADD", "XOR", "CMP", "JMP", "DEREF"]
OPCODE_TO_ID = {op: i for i, op in enumerate(OPCODES)}

# Value space: 8-bit registers (0..255) for exact associative RAM probes;
# 16-class compact values (4-bit) for end-to-end LM training so all architectures
# can learn exact syntax + semantics quickly and cleanly isolate memory capacity.
BYTE_BITS = 8
BYTE_CARDINALITY = 256


@dataclass
class BytecodeStep:
    step: int
    opcode: str
    dst: int
    src1: int
    src2: int
    imm: int
    written_val: int
    did_write: bool
    assembly: str


@dataclass
class BytecodeProgram:
    num_regs: int
    length: int
    steps: List[BytecodeStep]
    # Ground-truth register bank snapshot after each step: shape (length, num_regs)
    reg_history: np.ndarray
    # Active (initialized) register mask after each step: shape (length, num_regs)
    live_mask_history: np.ndarray
    # Pointer-chasing chains: list of (start_reg, hops, target_val) evaluated at end
    pointer_queries: List[Tuple[int, int, int]]


def generate_register_program(
    num_regs: int,
    length: int,
    seed: int,
    overwrite_prob: float = 0.65,
    pointer_fraction: float = 0.15,
) -> BytecodeProgram:
    """Compile a register-machine bytecode program with exact ground-truth traces.

    Phase 1 (steps 0..num_regs-1): Initialize all N live registers via LOAD
    (with a subset seeded as valid pointer indices 0..num_regs-1 so DEREF chains
    are well-formed).
    Phase 2 (steps num_regs..length-1): Execute mixed ALU, memory, control-flow,
    and pointer-chasing instructions (LOAD, STORE, ADD, XOR, CMP, JMP, DEREF),
    repeatedly overwriting registers to stress associative memory erasure.
    """
    rng = np.random.default_rng(seed)
    regs = np.zeros(num_regs, dtype=np.int32)
    live = np.zeros(num_regs, dtype=bool)
    reg_history = np.zeros((length, num_regs), dtype=np.int32)
    live_mask_history = np.zeros((length, num_regs), dtype=bool)
    steps: List[BytecodeStep] = []

    # Reserve a small set of registers as pointer chain nodes
    num_ptr_regs = max(3, min(12, int(num_regs * pointer_fraction)))
    ptr_regs = list(range(num_ptr_regs))
    # Build cyclic/acyclic pointer links among ptr_regs -> data reg
    ptr_targets = {}
    for idx in range(num_ptr_regs - 1):
        ptr_targets[ptr_regs[idx]] = ptr_regs[idx + 1]
    ptr_targets[ptr_regs[-1]] = int(rng.integers(0, num_regs))

    skip_next = False
    for t in range(length):
        if t < num_regs:
            # Initialization phase: LOAD every register so all N are live
            dst = t
            if dst in ptr_targets:
                val = ptr_targets[dst] % 256
            else:
                val = int(rng.integers(0, BYTE_CARDINALITY))
            regs[dst] = val
            live[dst] = True
            steps.append(
                BytecodeStep(
                    step=t,
                    opcode="LOAD",
                    dst=dst,
                    src1=0,
                    src2=0,
                    imm=val,
                    written_val=val,
                    did_write=True,
                    assembly=f"LOAD  R{dst:03d}, #{val:02X}",
                )
            )
        elif skip_next:
            # Skipped instruction due to taken JMP
            skip_next = False
            steps.append(
                BytecodeStep(
                    step=t,
                    opcode="JMP",
                    dst=0,
                    src1=0,
                    src2=0,
                    imm=0,
                    written_val=0,
                    did_write=False,
                    assembly="NOP   (JMP target skipped)",
                )
            )
        else:
            # Execution phase: mix of LOAD, STORE, ADD, XOR, CMP, JMP, DEREF
            # Avoid clobbering pointer chain registers too often so DEREF stays rich
            non_ptr = list(range(num_ptr_regs, num_regs))
            if not non_ptr:
                non_ptr = list(range(num_regs))
            dst = int(rng.choice(non_ptr)) if rng.random() < overwrite_prob else int(rng.integers(0, num_regs))
            src1 = int(rng.integers(0, num_regs))
            src2 = int(rng.integers(0, num_regs))

            p = rng.random()
            if p < 0.22:
                val = int(rng.integers(0, BYTE_CARDINALITY))
                regs[dst] = val
                live[dst] = True
                steps.append(
                    BytecodeStep(
                        step=t,
                        opcode="LOAD",
                        dst=dst,
                        src1=0,
                        src2=0,
                        imm=val,
                        written_val=val,
                        did_write=True,
                        assembly=f"LOAD  R{dst:03d}, #{val:02X}",
                    )
                )
            elif p < 0.40:
                val = int(regs[src1])
                regs[dst] = val
                live[dst] = True
                steps.append(
                    BytecodeStep(
                        step=t,
                        opcode="STORE",
                        dst=dst,
                        src1=src1,
                        src2=0,
                        imm=0,
                        written_val=val,
                        did_write=True,
                        assembly=f"STORE R{dst:03d}, R{src1:03d}  ;={val:02X}",
                    )
                )
            elif p < 0.60:
                val = int((regs[src1] + regs[src2]) % BYTE_CARDINALITY)
                regs[dst] = val
                live[dst] = True
                steps.append(
                    BytecodeStep(
                        step=t,
                        opcode="ADD",
                        dst=dst,
                        src1=src1,
                        src2=src2,
                        imm=0,
                        written_val=val,
                        did_write=True,
                        assembly=f"ADD   R{dst:03d}, R{src1:03d}, R{src2:03d}  ;={val:02X}",
                    )
                )
            elif p < 0.78:
                val = int(regs[src1] ^ regs[src2])
                regs[dst] = val
                live[dst] = True
                steps.append(
                    BytecodeStep(
                        step=t,
                        opcode="XOR",
                        dst=dst,
                        src1=src1,
                        src2=src2,
                        imm=0,
                        written_val=val,
                        did_write=True,
                        assembly=f"XOR   R{dst:03d}, R{src1:03d}, R{src2:03d}  ;={val:02X}",
                    )
                )
            elif p < 0.88:
                val = 1 if int(regs[src1]) > int(regs[src2]) else 0
                regs[dst] = val
                live[dst] = True
                steps.append(
                    BytecodeStep(
                        step=t,
                        opcode="CMP",
                        dst=dst,
                        src1=src1,
                        src2=src2,
                        imm=0,
                        written_val=val,
                        did_write=True,
                        assembly=f"CMP   R{dst:03d}, R{src1:03d}, R{src2:03d}  ;={val}",
                    )
                )
            elif p < 0.94:
                cond_val = int(regs[src1])
                taken = cond_val == 0
                if taken:
                    skip_next = True
                steps.append(
                    BytecodeStep(
                        step=t,
                        opcode="JMP",
                        dst=0,
                        src1=src1,
                        src2=0,
                        imm=1 if taken else 0,
                        written_val=0,
                        did_write=False,
                        assembly=f"JMPZ  R{src1:03d}, +2  ;{'TAKEN' if taken else 'FALL'}",
                    )
                )
            else:
                ptr_reg = int(rng.choice(ptr_regs))
                target_idx = int(regs[ptr_reg]) % num_regs
                val = int(regs[target_idx])
                regs[dst] = val
                live[dst] = True
                steps.append(
                    BytecodeStep(
                        step=t,
                        opcode="DEREF",
                        dst=dst,
                        src1=ptr_reg,
                        src2=target_idx,
                        imm=0,
                        written_val=val,
                        did_write=True,
                        assembly=f"DEREF R{dst:03d}, [R{ptr_reg:03d}->R{target_idx:03d}] ;={val:02X}",
                    )
                )

        reg_history[t] = regs
        live_mask_history[t] = live

    # Build multi-hop pointer-chasing queries (1, 2, 3 hops) at end of program
    pointer_queries: List[Tuple[int, int, int]] = []
    for hops in (1, 2, 3):
        for start in range(min(num_regs, 16)):
            cur = start
            for _ in range(hops):
                cur = int(regs[cur]) % num_regs
            pointer_queries.append((start, hops, int(regs[cur])))

    return BytecodeProgram(
        num_regs=num_regs,
        length=length,
        steps=steps,
        reg_history=reg_history,
        live_mask_history=live_mask_history,
        pointer_queries=pointer_queries,
    )


# ---------------------------------------------------------------------------
# Composite Instruction Bytecode Dataset for End-to-End Trained Models (Exp B)
# ---------------------------------------------------------------------------
# Each bytecode instruction is a single composite step t = (op_t, reg_t, val_t):
#   op_t  in {0: LOAD, 1: ADD, 2: XOR, 3: QUERY}
#   reg_t in {0 .. 159}
#   val_t in {0 .. 15} for write ops, or 16 (MASK) for QUERY
# Target at QUERY steps is the exact current 4-bit register value R[reg_t] in 0..15.

OP_LM_LOAD = 0
OP_LM_ADD = 1
OP_LM_XOR = 2
OP_LM_QUERY = 3
NUM_OPS_LM = 4
MAX_REGS_LM = 160
NUM_VALS_LM = 16
VAL_MASK_LM = 16  # input value token for QUERY steps
VOCAB_SIZE_LM = NUM_VALS_LM


def generate_lm_batch(
    batch_size: int,
    num_regs: int,
    num_writes: int,
    num_queries: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a batch of single-step composite bytecode instruction sequences.

    Returns:
      op_ids:     (B, T) long tensor
      reg_ids:    (B, T) long tensor
      val_ids:    (B, T) long tensor
      targets:    (B, T) long tensor (exact register value in 0..15 at QUERY positions)
      query_mask: (B, T) bool tensor
    """
    seq_len = num_writes + num_queries
    op_ids = np.zeros((batch_size, seq_len), dtype=np.int64)
    reg_ids = np.zeros((batch_size, seq_len), dtype=np.int64)
    val_ids = np.zeros((batch_size, seq_len), dtype=np.int64)
    targets = np.zeros((batch_size, seq_len), dtype=np.int64)
    qmask = np.zeros((batch_size, seq_len), dtype=bool)

    for b in range(batch_size):
        regs = np.zeros(num_regs, dtype=np.int64)
        perm = rng.permutation(num_regs)
        for step in range(num_writes):
            if step < num_regs:
                op = OP_LM_LOAD
                reg = int(perm[step])
                val = int(rng.integers(0, NUM_VALS_LM))
                regs[reg] = val
            else:
                reg = int(rng.integers(0, num_regs))
                val = int(rng.integers(0, NUM_VALS_LM))
                r = rng.random()
                if r < 0.70:
                    op = OP_LM_LOAD
                    regs[reg] = val
                elif r < 0.85:
                    op = OP_LM_ADD
                    regs[reg] = (regs[reg] + val) % NUM_VALS_LM
                else:
                    op = OP_LM_XOR
                    regs[reg] = regs[reg] ^ val
            op_ids[b, step] = op
            reg_ids[b, step] = reg
            val_ids[b, step] = val
            targets[b, step] = regs[reg]

        q_regs = rng.choice(num_regs, size=num_queries, replace=(num_queries > num_regs))
        for j, qr in enumerate(q_regs):
            pos = num_writes + j
            qr = int(qr)
            op_ids[b, pos] = OP_LM_QUERY
            reg_ids[b, pos] = qr
            val_ids[b, pos] = VAL_MASK_LM
            targets[b, pos] = int(regs[qr])
            qmask[b, pos] = True

    return (
        torch.from_numpy(op_ids).to(device),
        torch.from_numpy(reg_ids).to(device),
        torch.from_numpy(val_ids).to(device),
        torch.from_numpy(targets).to(device),
        torch.from_numpy(qmask).to(device),
    )
