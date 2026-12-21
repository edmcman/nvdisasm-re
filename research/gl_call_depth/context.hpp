#pragma once
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <cstdio>

inline bool create_context() {
    EGLDeviceEXT devices[8];
    EGLint count;
    auto query = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    if (!query || !query(8, devices, &count) || !eglBindAPI(EGL_OPENGL_API)) return false;
    for (int i = 0; i < count; ++i) {
        auto display = eglGetPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
        if (!eglInitialize(display, nullptr, nullptr)) continue;
        EGLint attrs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
        EGLConfig config;
        EGLint found;
        if (!eglChooseConfig(display, attrs, &config, 1, &found) || !found) continue;
        auto context = eglCreateContext(display, config, EGL_NO_CONTEXT, nullptr);
        if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context)) continue;
        std::printf("renderer %s\n", glGetString(GL_RENDERER));
        return true;
    }
    return false;
}
