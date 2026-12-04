//! Minimal, zero-bloat OpenGL 4.6 Core (DSA) loader: EGL on Linux, WGL on Windows.
//! Automatically selects the fastest NVIDIA GPU (prefers RTX 5070 unless FORGE_GPU is set).

#![allow(non_snake_case, non_upper_case_globals, dead_code)]

use anyhow::Result;
use std::ffi::{c_char, c_void, CString};
use std::ptr;

pub type GLenum = u32;
pub type GLuint = u32;
pub type GLint = i32;
pub type GLsizei = i32;
pub type GLsizeiptr = isize;
pub type GLintptr = isize;
pub type GLfloat = f32;
pub type GLboolean = u8;
pub type GLbitfield = u32;

// OpenGL constants
pub const GL_FALSE: GLboolean = 0;
pub const GL_TRUE: GLboolean = 1;
pub const GL_NO_ERROR: GLenum = 0;
pub const GL_VENDOR: GLenum = 0x1F00;
pub const GL_RENDERER: GLenum = 0x1F01;
pub const GL_VERSION: GLenum = 0x1F02;

pub const GL_COMPUTE_SHADER: GLenum = 0x91B9;
pub const GL_VERTEX_SHADER: GLenum = 0x8B31;
pub const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
pub const GL_COMPILE_STATUS: GLenum = 0x8B81;
pub const GL_LINK_STATUS: GLenum = 0x8B82;
pub const GL_INFO_LOG_LENGTH: GLenum = 0x8B84;

pub const GL_SHADER_STORAGE_BUFFER: GLenum = 0x90D2;
pub const GL_ARRAY_BUFFER: GLenum = 0x8892;
pub const GL_ELEMENT_ARRAY_BUFFER: GLenum = 0x8893;
pub const GL_DYNAMIC_DRAW: GLenum = 0x88E8;
pub const GL_STATIC_DRAW: GLenum = 0x88E4;
pub const GL_DYNAMIC_COPY: GLenum = 0x88EA;

pub const GL_SHADER_STORAGE_BARRIER_BIT: GLbitfield = 0x0000_2000;
pub const GL_TEXTURE_FETCH_BARRIER_BIT: GLbitfield = 0x0000_0008;
pub const GL_SHADER_IMAGE_ACCESS_BARRIER_BIT: GLbitfield = 0x0000_0020;
pub const GL_BUFFER_UPDATE_BARRIER_BIT: GLbitfield = 0x0000_0200;
pub const GL_ALL_BARRIER_BITS: GLbitfield = 0xFFFF_FFFF;

pub const GL_TEXTURE_2D: GLenum = 0x0DE1;
pub const GL_TEXTURE_3D: GLenum = 0x806F;
pub const GL_RGBA32F: GLenum = 0x8814;
pub const GL_RGBA16F: GLenum = 0x881A;
pub const GL_R32F: GLenum = 0x822E;
pub const GL_R16F: GLenum = 0x822D;
pub const GL_RGBA8: GLenum = 0x8058;
pub const GL_RGBA: GLenum = 0x1908;
pub const GL_RED: GLenum = 0x1903;
pub const GL_FLOAT: GLenum = 0x1406;
pub const GL_UNSIGNED_BYTE: GLenum = 0x1401;
pub const GL_UNSIGNED_INT: GLenum = 0x1405;
pub const GL_TRIANGLES: GLenum = 0x0004;

pub const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
pub const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
pub const GL_TEXTURE_WRAP_S: GLenum = 0x2802;
pub const GL_TEXTURE_WRAP_T: GLenum = 0x2803;
pub const GL_TEXTURE_WRAP_R: GLenum = 0x8072;
pub const GL_LINEAR: GLint = 0x2601;
pub const GL_NEAREST: GLint = 0x2600;
pub const GL_REPEAT: GLint = 0x2901;
pub const GL_CLAMP_TO_EDGE: GLint = 0x812F;

pub const GL_READ_ONLY: GLenum = 0x88B8;
pub const GL_WRITE_ONLY: GLenum = 0x88B9;
pub const GL_READ_WRITE: GLenum = 0x88BA;

pub const GL_FRAMEBUFFER: GLenum = 0x8D40;
pub const GL_FRAMEBUFFER_COMPLETE: GLenum = 0x8CD5;
pub const GL_COLOR_ATTACHMENT0: GLenum = 0x8CE0;
pub const GL_COLOR_ATTACHMENT1: GLenum = 0x8CE1;
pub const GL_COLOR_ATTACHMENT2: GLenum = 0x8CE2;
pub const GL_COLOR_ATTACHMENT3: GLenum = 0x8CE3;
pub const GL_COLOR_BUFFER_BIT: GLbitfield = 0x0000_4000;
pub const GL_DEPTH_TEST: GLenum = 0x0B71;
pub const GL_CULL_FACE: GLenum = 0x0B44;
pub const GL_BLEND: GLenum = 0x0BE2;
pub const GL_SCISSOR_TEST: GLenum = 0x0C11;

pub struct Gl {
    pub GetError: unsafe extern "system" fn() -> GLenum,
    pub GetString: unsafe extern "system" fn(GLenum) -> *const u8,
    pub Finish: unsafe extern "system" fn(),
    pub MemoryBarrier: unsafe extern "system" fn(GLbitfield),

    pub CreateShader: unsafe extern "system" fn(GLenum) -> GLuint,
    pub ShaderSource: unsafe extern "system" fn(GLuint, GLsizei, *const *const c_char, *const GLint),
    pub CompileShader: unsafe extern "system" fn(GLuint),
    pub GetShaderiv: unsafe extern "system" fn(GLuint, GLenum, *mut GLint),
    pub GetShaderInfoLog: unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub DeleteShader: unsafe extern "system" fn(GLuint),

    pub CreateProgram: unsafe extern "system" fn() -> GLuint,
    pub AttachShader: unsafe extern "system" fn(GLuint, GLuint),
    pub LinkProgram: unsafe extern "system" fn(GLuint),
    pub GetProgramiv: unsafe extern "system" fn(GLuint, GLenum, *mut GLint),
    pub GetProgramInfoLog: unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub DeleteProgram: unsafe extern "system" fn(GLuint),
    pub UseProgram: unsafe extern "system" fn(GLuint),

    pub GetUniformLocation: unsafe extern "system" fn(GLuint, *const c_char) -> GLint,
    pub ProgramUniform1i: unsafe extern "system" fn(GLuint, GLint, GLint),
    pub ProgramUniform1ui: unsafe extern "system" fn(GLuint, GLint, GLuint),
    pub ProgramUniform1f: unsafe extern "system" fn(GLuint, GLint, GLfloat),
    pub ProgramUniform2f: unsafe extern "system" fn(GLuint, GLint, GLfloat, GLfloat),
    pub ProgramUniform3f: unsafe extern "system" fn(GLuint, GLint, GLfloat, GLfloat, GLfloat),
    pub ProgramUniform4f: unsafe extern "system" fn(GLuint, GLint, GLfloat, GLfloat, GLfloat, GLfloat),
    pub ProgramUniform2i: unsafe extern "system" fn(GLuint, GLint, GLint, GLint),
    pub ProgramUniform3i: unsafe extern "system" fn(GLuint, GLint, GLint, GLint, GLint),

    pub DispatchCompute: unsafe extern "system" fn(GLuint, GLuint, GLuint),

    // DSA Buffers
    pub CreateBuffers: unsafe extern "system" fn(GLsizei, *mut GLuint),
    pub DeleteBuffers: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub NamedBufferData: unsafe extern "system" fn(GLuint, GLsizeiptr, *const c_void, GLenum),
    pub NamedBufferSubData: unsafe extern "system" fn(GLuint, GLintptr, GLsizeiptr, *const c_void),
    pub GetNamedBufferSubData: unsafe extern "system" fn(GLuint, GLintptr, GLsizeiptr, *mut c_void),
    pub BindBufferBase: unsafe extern "system" fn(GLenum, GLuint, GLuint),
    pub BindBufferRange: unsafe extern "system" fn(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr),
    pub BindBuffer: unsafe extern "system" fn(GLenum, GLuint),

    // DSA Textures
    pub CreateTextures: unsafe extern "system" fn(GLenum, GLsizei, *mut GLuint),
    pub DeleteTextures: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub TextureStorage2D: unsafe extern "system" fn(GLuint, GLsizei, GLenum, GLsizei, GLsizei),
    pub TextureStorage3D: unsafe extern "system" fn(GLuint, GLsizei, GLenum, GLsizei, GLsizei, GLsizei),
    pub TextureSubImage2D: unsafe extern "system" fn(GLuint, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *const c_void),
    pub TextureSubImage3D: unsafe extern "system" fn(GLuint, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, *const c_void),
    pub GetTextureImage: unsafe extern "system" fn(GLuint, GLint, GLenum, GLenum, GLsizei, *mut c_void),
    pub TextureParameteri: unsafe extern "system" fn(GLuint, GLenum, GLint),
    pub BindTextureUnit: unsafe extern "system" fn(GLuint, GLuint),
    pub BindImageTexture: unsafe extern "system" fn(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum),

    // Framebuffer & VAO for UV rasterization
    pub CreateFramebuffers: unsafe extern "system" fn(GLsizei, *mut GLuint),
    pub DeleteFramebuffers: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub NamedFramebufferTexture: unsafe extern "system" fn(GLuint, GLenum, GLuint, GLint),
    pub NamedFramebufferDrawBuffers: unsafe extern "system" fn(GLuint, GLsizei, *const GLenum),
    pub CheckNamedFramebufferStatus: unsafe extern "system" fn(GLuint, GLenum) -> GLenum,
    pub BindFramebuffer: unsafe extern "system" fn(GLenum, GLuint),
    pub Viewport: unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei),
    pub ClearColor: unsafe extern "system" fn(GLfloat, GLfloat, GLfloat, GLfloat),
    pub Clear: unsafe extern "system" fn(GLbitfield),
    pub Disable: unsafe extern "system" fn(GLenum),

    pub CreateVertexArrays: unsafe extern "system" fn(GLsizei, *mut GLuint),
    pub DeleteVertexArrays: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub BindVertexArray: unsafe extern "system" fn(GLuint),
    pub EnableVertexAttribArray: unsafe extern "system" fn(GLuint),
    pub VertexAttribPointer: unsafe extern "system" fn(GLuint, GLint, GLenum, GLboolean, GLsizei, *const c_void),
    pub DrawElements: unsafe extern "system" fn(GLenum, GLsizei, GLenum, *const c_void),
}

impl Gl {
    /// Build the function table from a platform symbol loader (EGL or WGL).
    pub fn load(get: &dyn Fn(&str) -> Result<*const c_void>) -> Result<Gl> {
        Ok(Gl {
                GetError: ld(get, "glGetError")?,
                GetString: ld(get, "glGetString")?,
                Finish: ld(get, "glFinish")?,
                MemoryBarrier: ld(get, "glMemoryBarrier")?,
                CreateShader: ld(get, "glCreateShader")?,
                ShaderSource: ld(get, "glShaderSource")?,
                CompileShader: ld(get, "glCompileShader")?,
                GetShaderiv: ld(get, "glGetShaderiv")?,
                GetShaderInfoLog: ld(get, "glGetShaderInfoLog")?,
                DeleteShader: ld(get, "glDeleteShader")?,
                CreateProgram: ld(get, "glCreateProgram")?,
                AttachShader: ld(get, "glAttachShader")?,
                LinkProgram: ld(get, "glLinkProgram")?,
                GetProgramiv: ld(get, "glGetProgramiv")?,
                GetProgramInfoLog: ld(get, "glGetProgramInfoLog")?,
                DeleteProgram: ld(get, "glDeleteProgram")?,
                UseProgram: ld(get, "glUseProgram")?,
                GetUniformLocation: ld(get, "glGetUniformLocation")?,
                ProgramUniform1i: ld(get, "glProgramUniform1i")?,
                ProgramUniform1ui: ld(get, "glProgramUniform1ui")?,
                ProgramUniform1f: ld(get, "glProgramUniform1f")?,
                ProgramUniform2f: ld(get, "glProgramUniform2f")?,
                ProgramUniform3f: ld(get, "glProgramUniform3f")?,
                ProgramUniform4f: ld(get, "glProgramUniform4f")?,
                ProgramUniform2i: ld(get, "glProgramUniform2i")?,
                ProgramUniform3i: ld(get, "glProgramUniform3i")?,
                DispatchCompute: ld(get, "glDispatchCompute")?,
                CreateBuffers: ld(get, "glCreateBuffers")?,
                DeleteBuffers: ld(get, "glDeleteBuffers")?,
                NamedBufferData: ld(get, "glNamedBufferData")?,
                NamedBufferSubData: ld(get, "glNamedBufferSubData")?,
                GetNamedBufferSubData: ld(get, "glGetNamedBufferSubData")?,
                BindBufferBase: ld(get, "glBindBufferBase")?,
                BindBufferRange: ld(get, "glBindBufferRange")?,
                BindBuffer: ld(get, "glBindBuffer")?,
                CreateTextures: ld(get, "glCreateTextures")?,
                DeleteTextures: ld(get, "glDeleteTextures")?,
                TextureStorage2D: ld(get, "glTextureStorage2D")?,
                TextureStorage3D: ld(get, "glTextureStorage3D")?,
                TextureSubImage2D: ld(get, "glTextureSubImage2D")?,
                TextureSubImage3D: ld(get, "glTextureSubImage3D")?,
                GetTextureImage: ld(get, "glGetTextureImage")?,
                TextureParameteri: ld(get, "glTextureParameteri")?,
                BindTextureUnit: ld(get, "glBindTextureUnit")?,
                BindImageTexture: ld(get, "glBindImageTexture")?,
                CreateFramebuffers: ld(get, "glCreateFramebuffers")?,
                DeleteFramebuffers: ld(get, "glDeleteFramebuffers")?,
                NamedFramebufferTexture: ld(get, "glNamedFramebufferTexture")?,
                NamedFramebufferDrawBuffers: ld(get, "glNamedFramebufferDrawBuffers")?,
                CheckNamedFramebufferStatus: ld(get, "glCheckNamedFramebufferStatus")?,
                BindFramebuffer: ld(get, "glBindFramebuffer")?,
                Viewport: ld(get, "glViewport")?,
                ClearColor: ld(get, "glClearColor")?,
                Clear: ld(get, "glClear")?,
                Disable: ld(get, "glDisable")?,
                CreateVertexArrays: ld(get, "glCreateVertexArrays")?,
                DeleteVertexArrays: ld(get, "glDeleteVertexArrays")?,
                BindVertexArray: ld(get, "glBindVertexArray")?,
                EnableVertexAttribArray: ld(get, "glEnableVertexAttribArray")?,
                VertexAttribPointer: ld(get, "glVertexAttribPointer")?,
                DrawElements: ld(get, "glDrawElements")?,
        })
    }
}

fn ld<T>(get: &dyn Fn(&str) -> Result<*const c_void>, name: &str) -> Result<T> {
    let p = get(name)?;
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

pub(crate) fn score_renderer(name: &str) -> i32 {
    let u = name.to_uppercase();
    let mut s = 0;
    if u.contains("NVIDIA") {
        s += 1000;
    } else if u.contains("RADEON RX") || u.contains("NAVI") || u.contains("RADEON PRO") {
        s += 600;
    } else if u.contains("ARC ") {
        s += 500;
    } else if u.contains("AMD") || u.contains("RADEON") || u.contains("INTEL") {
        s += 100;
    }
    if u.contains("5090") { s += 500; }
    else if u.contains("5080") { s += 450; }
    else if u.contains("5070") { s += 400; }
    else if u.contains("4090") { s += 380; }
    else if u.contains("4080") { s += 340; }
    else if u.contains("4070") { s += 300; }
    else if u.contains("3090") { s += 260; }
    else if u.contains("3080") { s += 240; }
    else if u.contains("3070") { s += 200; }
    else if u.contains("3060") { s += 160; }
    else if u.contains("7900") || u.contains("9070") { s += 320; }
    else if u.contains("7800") || u.contains("6900") { s += 260; }
    else if u.contains("7700") || u.contains("6800") { s += 220; }
    else if u.contains("6700") || u.contains("7600") { s += 180; }
    else if u.contains("6600") { s += 150; }
    if u.contains("TI") || u.contains("SUPER") || u.contains("XT") { s += 15; }
    if u.contains("LLVM") || u.contains("SOFTWARE") { s -= 1000; }
    s
}

#[cfg(not(windows))]
pub use egl_impl::EglContext;
#[cfg(windows)]
pub use crate::wgl::EglContext;

#[cfg(not(windows))]
mod egl_impl {
use super::*;
use anyhow::Context;
use anyhow::anyhow;
use std::ffi::{c_int, CStr};
use khronos_egl as egl;

// EGL extension constants
const EGL_PLATFORM_DEVICE_EXT: u32 = 0x313F;
const EGL_OPENGL_BIT: i32 = 0x0008;
const EGL_OPENGL_API: u32 = 0x30A2;
const EGL_CONTEXT_MAJOR_VERSION: i32 = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: i32 = 0x30FB;
const EGL_CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;
const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT: i32 = 0x0000_0001;

type EglQueryDevicesExtFn =
    unsafe extern "system" fn(max_devices: c_int, devices: *mut *mut c_void, num_devices: *mut c_int) -> u32;
type EglGetPlatformDisplayExtFn =
    unsafe extern "system" fn(platform: u32, native_display: *mut c_void, attrib_list: *const c_int) -> *mut c_void;

pub struct EglContext {
    _lib: egl::DynamicInstance<egl::EGL1_5>,
    display: egl::Display,
    context: egl::Context,
    pub gl: Gl,
    pub renderer: String,
    pub device_index: usize,
}

impl Drop for EglContext {
    fn drop(&mut self) {
        let _ = self._lib.make_current(self.display, None, None, None);
        let _ = self._lib.destroy_context(self.display, self.context);
        let _ = self._lib.terminate(self.display);
    }
}

fn load_fn<T>(egl_inst: &egl::DynamicInstance<egl::EGL1_5>, name: &str) -> Result<T> {
    let ptr = egl_inst
        .get_proc_address(name)
        .ok_or_else(|| anyhow!("Missing OpenGL/EGL symbol: {name}"))?;
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

impl EglContext {
    /// Create a headless OpenGL 4.6 Core context on `forced_device` or automatically
    /// pick the fastest available GPU (e.g. RTX 5070 over RTX 3060 Ti).
    pub fn new(forced_device: Option<usize>) -> Result<Self> {
        let egl_inst = unsafe {
            egl::DynamicInstance::<egl::EGL1_5>::load_required()
                .context("Failed to load libEGL.so.1")?
        };
        let query_devices: EglQueryDevicesExtFn = load_fn(&egl_inst, "eglQueryDevicesEXT")?;
        let get_platform_display: EglGetPlatformDisplayExtFn =
            load_fn(&egl_inst, "eglGetPlatformDisplayEXT")?;

        let mut devices = vec![ptr::null_mut(); 16];
        let mut num_devices: c_int = 0;
        let ok = unsafe { query_devices(devices.len() as c_int, devices.as_mut_ptr(), &mut num_devices) };
        if ok == 0 || num_devices <= 0 {
            return Err(anyhow!("No EGL devices available"));
        }
        devices.truncate(num_devices as usize);

        if let Some(idx) = forced_device {
            if idx >= devices.len() {
                return Err(anyhow!("FORGE_GPU={idx} out of range ({} EGL devices)", devices.len()));
            }
            return Self::create_on_device(egl_inst, get_platform_display, devices[idx], idx);
        }

        // Probe devices to pick the fastest GPU (RTX 5070 > RTX 3060 Ti > Mesa)
        let mut best: Option<(i32, usize)> = None;
        for (idx, &dev) in devices.iter().enumerate() {
            if let Ok(tmp) = Self::create_on_device_probe(&egl_inst, get_platform_display, dev) {
                let sc = score_renderer(&tmp);
                if best.as_ref().map(|b| sc > b.0).unwrap_or(true) {
                    best = Some((sc, idx));
                }
            }
        }
        let chosen = best.ok_or_else(|| anyhow!("No usable OpenGL 4.6 EGL device found"))?.1;
        Self::create_on_device(egl_inst, get_platform_display, devices[chosen], chosen)
    }

    fn create_on_device_probe(
        egl_inst: &egl::DynamicInstance<egl::EGL1_5>,
        get_platform_display: EglGetPlatformDisplayExtFn,
        dev: *mut c_void,
    ) -> Result<String> {
        let raw_disp = unsafe { get_platform_display(EGL_PLATFORM_DEVICE_EXT, dev, ptr::null()) };
        if raw_disp.is_null() {
            return Err(anyhow!("null display"));
        }
        let display = unsafe { egl::Display::from_ptr(raw_disp) };
        let _ = egl_inst.initialize(display).map_err(|e| anyhow!("{e:?}"))?;
        let res = (|| -> Result<String> {
            egl_inst.bind_api(EGL_OPENGL_API).map_err(|e| anyhow!("{e:?}"))?;
            let cfg_attribs = [egl::SURFACE_TYPE, egl::PBUFFER_BIT, egl::RENDERABLE_TYPE, EGL_OPENGL_BIT, egl::NONE];
            let cfg = egl_inst
                .choose_first_config(display, &cfg_attribs)
                .map_err(|e| anyhow!("{e:?}"))?
                .ok_or_else(|| anyhow!("no config"))?;
            let ctx_attribs = [
                EGL_CONTEXT_MAJOR_VERSION, 4,
                EGL_CONTEXT_MINOR_VERSION, 6,
                EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                egl::NONE,
            ];
            let ctx = egl_inst
                .create_context(display, cfg, None, &ctx_attribs)
                .map_err(|e| anyhow!("{e:?}"))?;
            egl_inst.make_current(display, None, None, Some(ctx)).map_err(|e| anyhow!("{e:?}"))?;
            let get_string: unsafe extern "system" fn(GLenum) -> *const u8 = load_fn(egl_inst, "glGetString")?;
            let rend = unsafe {
                let p = get_string(GL_RENDERER);
                if p.is_null() { String::new() } else { CStr::from_ptr(p as *const c_char).to_string_lossy().into_owned() }
            };
            let _ = egl_inst.make_current(display, None, None, None);
            let _ = egl_inst.destroy_context(display, ctx);
            Ok(rend)
        })();
        let _ = egl_inst.terminate(display);
        res
    }

    fn create_on_device(
        egl_inst: egl::DynamicInstance<egl::EGL1_5>,
        get_platform_display: EglGetPlatformDisplayExtFn,
        dev: *mut c_void,
        device_index: usize,
    ) -> Result<Self> {
        let raw_disp = unsafe { get_platform_display(EGL_PLATFORM_DEVICE_EXT, dev, ptr::null()) };
        if raw_disp.is_null() {
            return Err(anyhow!("eglGetPlatformDisplayEXT returned null for device {device_index}"));
        }
        let display = unsafe { egl::Display::from_ptr(raw_disp) };
        egl_inst.initialize(display).map_err(|e| anyhow!("eglInitialize failed: {e:?}"))?;
        egl_inst.bind_api(EGL_OPENGL_API).map_err(|e| anyhow!("eglBindAPI failed: {e:?}"))?;

        let cfg_attribs = [
            egl::SURFACE_TYPE, egl::PBUFFER_BIT,
            egl::RENDERABLE_TYPE, EGL_OPENGL_BIT,
            egl::NONE,
        ];
        let cfg = egl_inst
            .choose_first_config(display, &cfg_attribs)
            .map_err(|e| anyhow!("eglChooseConfig failed: {e:?}"))?
            .ok_or_else(|| anyhow!("No matching EGL config for OpenGL 4.6"))?;

        let ctx_attribs = [
            EGL_CONTEXT_MAJOR_VERSION, 4,
            EGL_CONTEXT_MINOR_VERSION, 6,
            EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            egl::NONE,
        ];
        let context = egl_inst
            .create_context(display, cfg, None, &ctx_attribs)
            .map_err(|e| anyhow!("eglCreateContext 4.6 failed: {e:?}"))?;
        egl_inst
            .make_current(display, None, None, Some(context))
            .map_err(|e| anyhow!("eglMakeCurrent failed: {e:?}"))?;

        let gl = Gl::load(&|n| load_fn::<*const c_void>(&egl_inst, n))?;

        let renderer = unsafe {
            let p = (gl.GetString)(GL_RENDERER);
            if p.is_null() {
                "Unknown".into()
            } else {
                CStr::from_ptr(p as *const c_char).to_string_lossy().into_owned()
            }
        };

        Ok(Self {
            _lib: egl_inst,
            display,
            context,
            gl,
            renderer,
            device_index,
        })
    }
}

}

impl Gl {
    pub fn compile_shader(&self, kind: GLenum, src: &str) -> Result<GLuint, String> {
        unsafe {
            let sh = (self.CreateShader)(kind);
            let ptrs = [src.as_ptr() as *const c_char];
            let lens = [src.len() as GLint];
            (self.ShaderSource)(sh, 1, ptrs.as_ptr(), lens.as_ptr());
            (self.CompileShader)(sh);
            let mut ok: GLint = 0;
            (self.GetShaderiv)(sh, GL_COMPILE_STATUS, &mut ok);
            if ok == 0 {
                let mut log_len: GLint = 0;
                (self.GetShaderiv)(sh, GL_INFO_LOG_LENGTH, &mut log_len);
                let mut buf = vec![0u8; log_len.max(1) as usize];
                let mut written: GLsizei = 0;
                (self.GetShaderInfoLog)(sh, log_len, &mut written, buf.as_mut_ptr() as *mut c_char);
                (self.DeleteShader)(sh);
                buf.truncate(written.max(0) as usize);
                return Err(String::from_utf8_lossy(&buf).into_owned());
            }
            Ok(sh)
        }
    }

    pub fn compile_compute(&self, src: &str) -> Result<GLuint, String> {
        let sh = self.compile_shader(GL_COMPUTE_SHADER, src)?;
        unsafe {
            let prog = (self.CreateProgram)();
            (self.AttachShader)(prog, sh);
            (self.LinkProgram)(prog);
            (self.DeleteShader)(sh);
            let mut ok: GLint = 0;
            (self.GetProgramiv)(prog, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                let mut log_len: GLint = 0;
                (self.GetProgramiv)(prog, GL_INFO_LOG_LENGTH, &mut log_len);
                let mut buf = vec![0u8; log_len.max(1) as usize];
                let mut written: GLsizei = 0;
                (self.GetProgramInfoLog)(prog, log_len, &mut written, buf.as_mut_ptr() as *mut c_char);
                (self.DeleteProgram)(prog);
                buf.truncate(written.max(0) as usize);
                return Err(String::from_utf8_lossy(&buf).into_owned());
            }
            Ok(prog)
        }
    }

    pub fn compile_graphics(&self, vs_src: &str, fs_src: &str) -> Result<GLuint, String> {
        let vs = self.compile_shader(GL_VERTEX_SHADER, vs_src)?;
        let fs = match self.compile_shader(GL_FRAGMENT_SHADER, fs_src) {
            Ok(f) => f,
            Err(e) => {
                unsafe { (self.DeleteShader)(vs) };
                return Err(e);
            }
        };
        unsafe {
            let prog = (self.CreateProgram)();
            (self.AttachShader)(prog, vs);
            (self.AttachShader)(prog, fs);
            (self.LinkProgram)(prog);
            (self.DeleteShader)(vs);
            (self.DeleteShader)(fs);
            let mut ok: GLint = 0;
            (self.GetProgramiv)(prog, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                let mut log_len: GLint = 0;
                (self.GetProgramiv)(prog, GL_INFO_LOG_LENGTH, &mut log_len);
                let mut buf = vec![0u8; log_len.max(1) as usize];
                let mut written: GLsizei = 0;
                (self.GetProgramInfoLog)(prog, log_len, &mut written, buf.as_mut_ptr() as *mut c_char);
                (self.DeleteProgram)(prog);
                buf.truncate(written.max(0) as usize);
                return Err(String::from_utf8_lossy(&buf).into_owned());
            }
            Ok(prog)
        }
    }

    pub fn uloc(&self, prog: GLuint, name: &str) -> GLint {
        let c = CString::new(name).unwrap();
        unsafe { (self.GetUniformLocation)(prog, c.as_ptr()) }
    }

    pub fn set_i(&self, prog: GLuint, name: &str, v: i32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform1i)(prog, l, v) }; }
    }
    pub fn set_u(&self, prog: GLuint, name: &str, v: u32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform1ui)(prog, l, v) }; }
    }
    pub fn set_f(&self, prog: GLuint, name: &str, v: f32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform1f)(prog, l, v) }; }
    }
    pub fn set_2f(&self, prog: GLuint, name: &str, a: f32, b: f32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform2f)(prog, l, a, b) }; }
    }
    pub fn set_3f(&self, prog: GLuint, name: &str, a: f32, b: f32, c: f32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform3f)(prog, l, a, b, c) }; }
    }
    pub fn set_4f(&self, prog: GLuint, name: &str, a: f32, b: f32, c: f32, d: f32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform4f)(prog, l, a, b, c, d) }; }
    }
    pub fn set_2i(&self, prog: GLuint, name: &str, a: i32, b: i32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform2i)(prog, l, a, b) }; }
    }
    pub fn set_3i(&self, prog: GLuint, name: &str, a: i32, b: i32, c: i32) {
        let l = self.uloc(prog, name);
        if l >= 0 { unsafe { (self.ProgramUniform3i)(prog, l, a, b, c) }; }
    }

    pub fn new_buffer(&self, bytes: usize, data: Option<&[u8]>) -> GLuint {
        let mut id = 0;
        unsafe {
            (self.CreateBuffers)(1, &mut id);
            let ptr = data.map(|d| d.as_ptr() as *const c_void).unwrap_or(ptr::null());
            (self.NamedBufferData)(id, bytes as GLsizeiptr, ptr, GL_DYNAMIC_DRAW);
        }
        id
    }

    pub fn write_buffer<T: bytemuck::Pod>(&self, buf: GLuint, data: &[T]) {
        let bytes = bytemuck::cast_slice::<T, u8>(data);
        unsafe {
            (self.NamedBufferSubData)(buf, 0, bytes.len() as GLsizeiptr, bytes.as_ptr() as *const c_void);
        }
    }

    pub fn read_buffer<T: bytemuck::Pod>(&self, buf: GLuint, out: &mut [T]) {
        let bytes = bytemuck::cast_slice_mut::<T, u8>(out);
        unsafe {
            (self.GetNamedBufferSubData)(buf, 0, bytes.len() as GLsizeiptr, bytes.as_mut_ptr() as *mut c_void);
        }
    }

    pub fn delete_buffer(&self, buf: GLuint) {
        if buf != 0 {
            unsafe { (self.DeleteBuffers)(1, &buf) };
        }
    }

    pub fn delete_program(&self, prog: GLuint) {
        if prog != 0 {
            unsafe { (self.DeleteProgram)(prog) };
        }
    }

    pub fn delete_texture(&self, tex: GLuint) {
        if tex != 0 {
            unsafe { (self.DeleteTextures)(1, &tex) };
        }
    }
}
