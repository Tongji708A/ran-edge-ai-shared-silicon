    .text
    .align 2
    .globl ime_pressure
    .type ime_pressure,@function
ime_pressure:
    vsetvli t0,zero,e32,m2,ta,ma
    vmv.v.i v16,0
    vmv.v.i v18,0
    vmv.v.i v20,0
    vmv.v.i v22,0
    vsetvli t0,zero,e16,m1,ta,ma
    vle16.v v2,(a0)
    vle16.v v8,(a1)
1:
    .word 0x9e81482b
    .word 0x9e81492b
    .word 0x9e814a2b
    .word 0x9e814b2b
    addi a2,a2,-1
    bnez a2,1b
    vsetvli t0,zero,e32,m2,ta,ma
    vse32.v v16,(a3)
    addi a3,a3,256
    vse32.v v18,(a3)
    addi a3,a3,256
    vse32.v v20,(a3)
    addi a3,a3,256
    vse32.v v22,(a3)
    ret
    .size ime_pressure,.-ime_pressure
    .section .note.GNU-stack,"",@progbits
