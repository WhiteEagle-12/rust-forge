//! Windows OpenGL 4.6 Core context through WGL on a hidden window.
//! Windows drivers do not expose EGL for desktop OpenGL, so this replaces the EGL path.
//! The driver picks the GPU; `FORGE_GPU` is ignored here.

#![allow(non_snake_case, clippy::upper_case_acronyms)]

use crate::gl_raw::{Gl, GL_RENDERER};
use anyhow::{anyhow, Result};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;

type HANDLE = *mut c_void;

#[repr(C)]
struct PIXELFORMATDESCRIPTOR {
    nSize: u16,
    nVersion: u16,
    dwFlags: u32,
    iPixelType: u8,
    cColorBits: u8,
    cRedBits: u8,
    cRedShift: u8,
    cGreenBits: u8,
    cGreenShift: u8,
    cBlueBits: u8,
    cBlueShift: u8,
    cAlphaBits: u8,
    cAlphaShift: u8,
    cAccumBits: u8,
    cAccumRedBits: u8,
    cAccumGreenBits: u8,
    cAccumBlueBits: u8,
    cAccumAlphaBits: u8,
    cDepthBits: u8,
    cStencilBits: u8,
    cAuxBuffers: u8,
    iLayerType: u8,
    bReserved: u8,
    dwLayerMask: u32,
    dwVisibleMask: u32,
    dwDamageMask: u32,
}

#[link(name = "user32")]
unsafe extern "system" {
    fn CreateWindowExA(
        ex_style: u32, class: *const c_char, title: *const c_char, style: u32,
        x: i32, y: i32, w: i32, h: i32,
        parent: HANDLE, menu: HANDLE, instance: HANDLE, param: *mut c_void,
    ) -> HANDLE;
    fn DestroyWindow(hwnd: HANDLE) -> i32;
    fn GetDC(hwnd: HANDLE) -> HANDLE;
    fn ReleaseDC(hwnd: HANDLE, hdc: HANDLE) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn ChoosePixelFormat(hdc: HANDLE, pfd: *const PIXELFORMATDESCRIPTOR) -> i32;
    fn SetPixelFormat(hdc: HANDLE, format: i32, pfd: *const PIXELFORMATDESCRIPTOR) -> i32;
}

#[link(name = "opengl32")]
unsafe extern "system" {
    fn wglCreateContext(hdc: HANDLE) -> HANDLE;
    fn wglDeleteContext(hglrc: HANDLE) -> i32;
    fn wglMakeCurrent(hdc: HANDLE, hglrc: HANDLE) -> i32;
    fn wglGetProcAddress(name: *const c_char) -> *const c_void;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleA(name: *const c_char) -> HANDLE;
    fn GetProcAddress(module: HANDLE, name: *const c_char) -> *const c_void;
}

type WglCreateContextAttribsArb = unsafe extern "system" fn(HANDLE, HANDLE, *const i32) -> HANDLE;

const PFD_DOUBLEBUFFER: u32 = 0x1;
const PFD_DRAW_TO_WINDOW: u32 = 0x4;
const PFD_SUPPORT_OPENGL: u32 = 0x20;
const WS_POPUP: u32 = 0x8000_0000;
const WGL_CONTEXT_MAJOR_VERSION_ARB: i32 = 0x2091;
const WGL_CONTEXT_MINOR_VERSION_ARB: i32 = 0x2092;
const WGL_CONTEXT_PROFILE_MASK_ARB: i32 = 0x9126;
const WGL_CONTEXT_CORE_PROFILE_BIT_ARB: i32 = 0x1;

pub struct EglContext {
    hwnd: HANDLE,
    hdc: HANDLE,
    hglrc: HANDLE,
    pub gl: Gl,
    pub renderer: String,
    pub device_index: usize,
}

impl Drop for EglContext {
    fn drop(&mut self) {
        unsafe {
            wglMakeCurrent(ptr::null_mut(), ptr::null_mut());
            wglDeleteContext(self.hglrc);
            ReleaseDC(self.hwnd, self.hdc);
            DestroyWindow(self.hwnd);
        }
    }
}

/// wglGetProcAddress returns null (or 1, 2, 3, -1) for OpenGL 1.1 functions,
/// which live in opengl32.dll itself.
fn get_proc(name: &str) -> Result<*const c_void> {
    let c = CString::new(name)?;
    unsafe {
        let p = wglGetProcAddress(c.as_ptr());
        if !matches!(p as isize, -1 | 0 | 1 | 2 | 3) {
            return Ok(p);
        }
        let module = GetModuleHandleA(c"opengl32.dll".as_ptr());
        let p = GetProcAddress(module, c.as_ptr());
        if p.is_null() {
            return Err(anyhow!("Missing OpenGL symbol: {name}"));
        }
        Ok(p)
    }
}

impl EglContext {
    pub fn new(_forced_device: Option<usize>) -> Result<Self> {
        unsafe {
            let hinst = GetModuleHandleA(ptr::null());
            let hwnd = CreateWindowExA(
                0, c"STATIC".as_ptr(), c"forge".as_ptr(), WS_POPUP,
                0, 0, 1, 1, ptr::null_mut(), ptr::null_mut(), hinst, ptr::null_mut(),
            );
            if hwnd.is_null() {
                return Err(anyhow!("Failed to create hidden window for OpenGL"));
            }
            let hdc = GetDC(hwnd);
            let mut pfd: PIXELFORMATDESCRIPTOR = std::mem::zeroed();
            pfd.nSize = std::mem::size_of::<PIXELFORMATDESCRIPTOR>() as u16;
            pfd.nVersion = 1;
            pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
            pfd.cColorBits = 32;
            pfd.cDepthBits = 24;
            let fmt = ChoosePixelFormat(hdc, &pfd);
            if fmt == 0 || SetPixelFormat(hdc, fmt, &pfd) == 0 {
                ReleaseDC(hwnd, hdc);
                DestroyWindow(hwnd);
                return Err(anyhow!("No OpenGL pixel format available"));
            }

            // A legacy context is needed to load wglCreateContextAttribsARB.
            let legacy = wglCreateContext(hdc);
            if legacy.is_null() || wglMakeCurrent(hdc, legacy) == 0 {
                ReleaseDC(hwnd, hdc);
                DestroyWindow(hwnd);
                return Err(anyhow!("Failed to create an OpenGL context. Update the GPU driver."));
            }
            let create_attribs = wglGetProcAddress(c"wglCreateContextAttribsARB".as_ptr());
            let hglrc = if create_attribs.is_null() {
                ptr::null_mut()
            } else {
                let f: WglCreateContextAttribsArb = std::mem::transmute(create_attribs);
                let attribs = [
                    WGL_CONTEXT_MAJOR_VERSION_ARB, 4,
                    WGL_CONTEXT_MINOR_VERSION_ARB, 6,
                    WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
                    0,
                ];
                f(hdc, ptr::null_mut(), attribs.as_ptr())
            };
            wglMakeCurrent(ptr::null_mut(), ptr::null_mut());
            wglDeleteContext(legacy);
            if hglrc.is_null() || wglMakeCurrent(hdc, hglrc) == 0 {
                ReleaseDC(hwnd, hdc);
                DestroyWindow(hwnd);
                return Err(anyhow!("This GPU driver does not support OpenGL 4.6. Update the GPU driver."));
            }

            let mut ctx = Self {
                hwnd,
                hdc,
                hglrc,
                gl: Gl::load(&get_proc)?,
                renderer: String::new(),
                device_index: 0,
            };
            let p = (ctx.gl.GetString)(GL_RENDERER);
            ctx.renderer = if p.is_null() {
                "Unknown".into()
            } else {
                CStr::from_ptr(p as *const c_char).to_string_lossy().into_owned()
            };
            Ok(ctx)
        }
    }
}
