#include "context.hpp"
#include <limits>
#include <string>
#include <string_view>
#include <initializer_list>

int main(int argc, char** argv) {
    std::string_view mode = argc == 1 ? "original" : argv[1];
    if (!create_context()) return 1;
    GLuint fbo, rb, program;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA32F, 1, 1);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) return 1;
    glViewport(0, 0, 1, 1);
    constexpr auto fp = GL_FRAGMENT_PROGRAM_ARB;
    GLint limit, instructions;
    glGetProgramivARB(fp, GL_MAX_PROGRAM_CALL_DEPTH_NV, &limit);
    glGetProgramivARB(fp, GL_MAX_PROGRAM_EXEC_INSTRUCTIONS_NV, &instructions);
    std::printf("max depth %d instructions %d\n", limit, instructions);
    glGenProgramsARB(1, &program);
    glBindProgramARB(fp, program);
    glEnable(fp);
    bool ok = glGetError() == GL_NO_ERROR;
    for (int depth : {1, 2, 8, 31, 32, 33, 34, 64}) {
        std::string src = R"(!!ARBfp1.0
OPTION NV_fragment_program2;
TEMP tmp;
MOV tmp, program.local[0];
MOV result.color, tmp;
CAL level0;
MOV tmp.w, 1;
MOV result.color, tmp;
RET;
)";
        for (int i = 0; i < depth; ++i) {
            src += "level" + std::to_string(i) + ":\nADD tmp.y, tmp.y, 1;\nMOV result.color, tmp;\n";
            if (i + 1 < depth) src += "CAL level" + std::to_string(i + 1) + ";\n";
            src += "ADD tmp.z, tmp.z, 1;\nMOV result.color, tmp;\nRET;\n";
        }
        src += "END\n";
        glProgramStringARB(fp, GL_PROGRAM_FORMAT_ASCII_ARB, src.size(), src.data());
        if (auto err = glGetError()) {
            GLint pos;
            glGetIntegerv(GL_PROGRAM_ERROR_POSITION_ARB, &pos);
            std::printf("%d error %x at %d: %s\n", depth, err, pos, glGetString(GL_PROGRAM_ERROR_STRING_ARB));
            ok = false;
            continue;
        }
        glProgramLocalParameter4fARB(fp, 0, depth, 0, 0, 0);
        glClearColor(-1, -1, -1, -1);
        glClear(GL_COLOR_BUFFER_BIT);
        glRectf(-1, -1, 1, 1);
        float pixel[4];
        glReadPixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, pixel);
        auto error = glGetError();
        std::printf("%d -> %g %g %g %g err=%x\n", depth, pixel[0], pixel[1], pixel[2], pixel[3], error);
        bool patched = depth >= 31 && mode != "original";
        int deepest = mode == "active" && patched ? 15 : depth - (mode == "paired" && patched);
        int final_depth = mode == "nodec";
        ok &= !error && pixel[1] == deepest && pixel[2] == depth &&
              pixel[3] == (patched ? final_depth : 1) &&
              pixel[0] == (patched ? final_depth * std::numeric_limits<float>::denorm_min() : depth);
    }
    return !ok;
}
