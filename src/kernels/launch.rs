//! Shared launch geometry and argument packing helpers.

use std::ffi::c_void;
use crate::gpu::{Function};

pub(crate) fn launch_1d(func: &Function, total: usize, params: &mut [*mut c_void]) -> Result<(), String> {
    let block: u32 = 256;
    let grid: u32 = ((total as u32) + block - 1) / block;
    func.launch((grid, 1, 1), (block, 1, 1), 0, params)?;
    Ok(())
}

pub(crate) fn grid_for(total: usize) -> u32 {
    ((total + 255) / 256) as u32
}
