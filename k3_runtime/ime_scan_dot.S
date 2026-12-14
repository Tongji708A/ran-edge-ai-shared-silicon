    .text
    .align 2
    .globl ime_dot_blocks
    .type ime_dot_blocks,@function
ime_dot_blocks:
    vsetvli t0, zero, e32, m2, ta, ma
    vmv.v.i v16, 0
    vsetvli t0, zero, e16, m1, ta, ma
1:
    vle16.v v2, (a0)
    vle16.v v8, (a1)
    .word 0x9e81482b
    addi a0, a0, 128
    addi a1, a1, 128
    addi a2, a2, -1
    bnez a2, 1b
    vsetvli t0, zero, e32, m2, ta, ma
    vse32.v v16, (a3)
    ret
    .size ime_dot_blocks, .-ime_dot_blocks

    .align 2
    .globl rvv_dot_re
    .type rvv_dot_re,@function
rvv_dot_re:
    vsetvli t0, a6, e32, m2, ta, ma
    vfmv.v.f v16, fa0
    vsetvli t0, a6, e16, m1, ta, ma
1:
    vle16.v v8, (a0)
    flh ft0, (a1)
    vfwmacc.vf v16, ft0, v8
    add a0, a0, a4
    addi a1, a1, 2
    addi a2, a2, -1
    bnez a2, 1b
    vfncvt.f.f.w v8, v16
    beqz a5, 2f
    vfmax.vf v8, v8, fa1
2:
    vse16.v v8, (a3)
    ret
    .size rvv_dot_re, .-rvv_dot_re
    .section .note.GNU-stack,"",@progbits

