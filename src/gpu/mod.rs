//! Internal shared wgpu infrastructure for the model GPU backends.
//!
//! Model modules keep their own shaders, plans, limits and scheduling; this
//! module holds the reusable adapter, buffer, upload/readback, binding and
//! dispatch helpers so no model imports GPU infrastructure through another.

pub(crate) mod bindings;
pub(crate) mod buffers;
pub(crate) mod device;
pub(crate) mod dispatch;
pub(crate) mod layout;
pub(crate) mod readback;
pub(crate) mod shaders;
pub(crate) mod upload;
