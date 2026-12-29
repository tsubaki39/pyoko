//! Eight-byte-aligned exchange buffers for JavaScript.

use std::mem::MaybeUninit;

#[unsafe(no_mangle)]
pub extern "C" fn pyoko_alloc(bytes: usize) -> *mut MaybeUninit<u64> {
    const { assert!(size_of::<pyoko::Frame>() == 48) }
    Box::into_raw(Box::<[u64]>::new_uninit_slice(bytes.div_ceil(8))).cast()
}

/// # Safety
/// Use the same pointer and byte count returned by pyoko_alloc exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_dealloc(data: *mut MaybeUninit<u64>, bytes: usize) {
    let slice = std::ptr::slice_from_raw_parts_mut(data, bytes.div_ceil(8));
    drop(unsafe { Box::from_raw(slice) });
}
