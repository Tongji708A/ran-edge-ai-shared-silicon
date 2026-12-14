    .text
    .align 2
    .globl fp_dot
    .type fp_dot,@function
fp_dot:
    vsetvli t0, zero, e32, m2, ta, ma
    vmv.v.i v16, 0
    vsetvli t0, zero, e16, m1, ta, ma
    vle16.v v2, (a0)
    vle16.v v8, (a1)
    .word 0x9e81482b /* smt.vfwmadot v16, v2, v8 */
    vsetvli t0, zero, e32, m2, ta, ma
    vse32.v v16, (a2)
    ret
    .size fp_dot, .-fp_dot

    .align 2
    .globl int_dot
    .type int_dot,@function
int_dot:
    vsetvli t0, zero, e32, m2, ta, ma
    vmv.v.i v16, 0
    vsetvli t0, zero, e8, m1, ta, ma
    vle8.v v2, (a0)
    vle8.v v8, (a1)
    .word 0xe281382b /* smt.vmadot v16, v2, v8, i8 */
    vsetvli t0, zero, e32, m2, ta, ma
    vse32.v v16, (a2)
    ret
    .size int_dot, .-int_dot
    .section .note.GNU-stack,"",@progbits
