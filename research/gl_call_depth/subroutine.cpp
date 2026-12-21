#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include "context.hpp"

int main(int argc, char** argv) {
    if (!create_context()) return 1;
    const char* source = argc == 1 ? R"(#version 460
subroutine float F(float x);
subroutine(F) float a(float x){return exp(x);}
subroutine(F) float b(float x){return sin(x);}
subroutine uniform F func;
layout(local_size_x=32) in;
layout(std430,binding=0) buffer Data {float arr[];};
void main(){uint i=gl_GlobalInvocationID.x;arr[i]=func(arr[i]);})" : R"(#version 460
subroutine vec2 F(float x);
subroutine(F) vec2 a(float x){return vec2(exp(x), bitCount(floatBitsToUint(x)));}
subroutine(F) vec2 b(float x){return vec2(sin(x), bitCount(floatBitsToUint(x)));}
subroutine uniform F func;
layout(local_size_x=32) in;
layout(std430,binding=0) buffer Data {vec4 arr[];};
void main(){
 uint i=gl_GlobalInvocationID.x;
 vec4 v=arr[i];
 float pre=bitCount(floatBitsToUint(v.y));
 vec2 r=func(v.x);
 arr[i]=vec4(r.x,pre,r.y,bitCount(floatBitsToUint(r.x)));
})";
    auto program = glCreateShaderProgramv(GL_COMPUTE_SHADER, 1, &source);
    GLint linked;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    char log[2048] = {};
    glGetProgramInfoLog(program, sizeof log, nullptr, log);
    std::printf("link %d %s\n", linked, log);
    if (!linked || argc == 1) return !linked;
    glUseProgram(program);
    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
    float expected = std::strtof(argv[1], nullptr);
    for (auto name : {"a", "b"}) {
        float rows[32][4]{};
        for (auto& row : rows) {
            row[0] = 0.5f;
            row[1] = 1;
        }
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof rows, rows, GL_DYNAMIC_COPY);
        auto index = glGetSubroutineIndex(program, GL_COMPUTE_SHADER, name);
        glUniformSubroutinesuiv(GL_COMPUTE_SHADER, 1, &index);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof rows, rows);
        if (glGetError() != GL_NO_ERROR) return 1;
        float reference = *name == 'a' ? std::exp(0.5f) : std::sin(0.5f);
        auto r = rows[0];
        std::printf("%s result=%g before=%.0f inside=%.0f after=%.0f\n", name, r[0], r[1], r[2], r[3]);
        for (auto& row : rows)
            if (!(std::abs(row[0] - reference) < 1e-5f) ||
                row[1] != expected || row[2] != expected || row[3] != expected) return 1;
    }
}
