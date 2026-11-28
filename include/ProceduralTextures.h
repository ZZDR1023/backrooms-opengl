#ifndef PROCEDURAL_TEXTURES_H
#define PROCEDURAL_TEXTURES_H

#include <glad/glad.h>

class Shader;

namespace backrooms {

class ProceduralTextures {
public:
    ProceduralTextures() = default;
    ~ProceduralTextures();

    ProceduralTextures(const ProceduralTextures&) = delete;
    ProceduralTextures& operator=(const ProceduralTextures&) = delete;

    // Multi-threaded synthesis of all 5 runtime algorithmic textures + mipmaps + anisotropic filtering:
    // 0: Wallpaper, 1: Damp Carpet, 2: Acoustic Ceiling, 3: Multi-Band Noise, 4: Fluorescent Lamp Diffuser Spot
    void init();
    void bindAll() const;
    void release();

    GLuint wallpaperTex() const { return texWallpaper_; }
    GLuint carpetTex() const    { return texCarpet_; }
    GLuint ceilingTex() const   { return texCeiling_; }
    GLuint noiseTex() const     { return texNoise_; }
    GLuint lampTex() const      { return texLamp_; }
    double initTimeMs() const   { return initTimeMs_; }

private:
    GLuint texWallpaper_ = 0;
    GLuint texCarpet_    = 0;
    GLuint texCeiling_   = 0;
    GLuint texNoise_     = 0;
    GLuint texLamp_      = 0;
    double initTimeMs_   = 0.0;
};

class PostProcessor {
public:
    PostProcessor() = default;
    ~PostProcessor();

    PostProcessor(const PostProcessor&) = delete;
    PostProcessor& operator=(const PostProcessor&) = delete;

    void init(int width, int height);
    void resize(int width, int height);
    void beginScenePass() const;
    void endSceneAndDrawPost(const Shader& postShader, float timeSeconds);
    void release();

    int width() const { return width_; }
    int height() const { return height_; }

private:
    int width_ = 0;
    int height_ = 0;
    GLuint fbo_ = 0;
    GLuint colorTex_ = 0;
    GLuint rboDepth_ = 0;
    GLuint quadVao_ = 0;
    GLuint quadVbo_ = 0;

    // Cached uniform locations (eliminates per-frame glGetUniformLocation lookups)
    GLuint cachedProgram_ = 0;
    GLint locSceneTex_    = -1;
    GLint locResolution_  = -1;
    GLint locTime_        = -1;

    void createAttachments(int width, int height);
};

} // namespace backrooms

#endif // PROCEDURAL_TEXTURES_H
