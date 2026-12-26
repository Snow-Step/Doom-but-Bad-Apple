//
// Copyright(C) 2026 Doom But Bad Apple authors
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU General Public License
// as published by the Free Software Foundation; either version 2
// of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// Mosaic renderer that replaces the Doom screen with Bad Apple frames.
//
// Scales the 640x400 screen to the tile grid and draws, in every cell, the frame
// whose brightness fits best. When zoomed in, full-size frames take the place of
// the tiles.
//

#include <glad/glad.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __SSE2__
#include <emmintrin.h>
#endif
#include <png.h>

#include "i_mosaic.h"
#include "i_system.h"
#include "i_video.h"

#define TILE_SIZE 32

#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

// Tile resolutions. block is how many cells per side a tile is split into for
// matching. With 2, the layout of the brightness is compared as well, to find the
// most similar frame. With 1, only the brightness counts, and each position uses
// a fixed one of the candidates for that brightness.
typedef struct
{
    const char *name;
    int tiles_w, tiles_h;
    int block;
} mosaic_mode_t;

static const mosaic_mode_t modes[] =
{
    { "160X100", 160, 100, 2 },
    { "320X200", 320, 200, 1 },
    { "480X360", 480, 360, 1 },   // 4x4 pixels per tile in QHD fullscreen
    { "640X480", 640, 480, 1 },   // 3x3 pixels per tile in QHD fullscreen
};

#define NUM_MODES ((int) (sizeof(modes) / sizeof(modes[0])))
#define DEFAULT_MODE 2
#define MAX_BLOCK 2
#define MAX_FEATURE (MAX_BLOCK * MAX_BLOCK)
#define MAX_GRID_W 640
#define MAX_GRID_H 480
#define MAX_GRID (MAX_GRID_W * MAX_GRID_H)
#define TILE_BYTES (TILE_SIZE * TILE_SIZE * 3)

// GPUs guarantee few array texture layers (2048 even on the RTX 40 series), so
// instead of one layer per frame, each 1024x1024 layer holds 32x32 of them.
#define ATLAS_TILES 32
#define ATLAS_SIZE (ATLAS_TILES * TILE_SIZE)
#define TILES_PER_LAYER (ATLAS_TILES * ATLAS_TILES)
#define ATLAS_MAX_LOD 5   // the level where a 32x32 tile becomes 1x1

// Doom is mostly dark, so using it as is would pick much the same frames
// everywhere. The further below 1, the brighter the dark areas get.
#define LUMA_GAMMA 0.6

// How many frames are rotated per brightness. Fewer frames mean less grain and a
// sharper picture, but the same scenes show up often when zoomed in. So flat areas
// use many, and edges, where the brightness differs from a neighbouring cell by
// more than edge, use few.
typedef struct
{
    int edge;
    int count;
} choice_set_t;

static const choice_set_t choice_sets[] = { { 0, 128 }, { 16, 64 }, { 40, 16 } };

#define NUM_CHOICE_SETS ((int) (sizeof(choice_sets) / sizeof(choice_sets[0])))
#define MAX_CHOICES 128

// Side length of the blue noise pattern, which repeats at this size.
#define BLUE_SIZE 64

// Penalty for rough texture inside a tile when picking candidates. Higher values
// prefer smooth frames even if their brightness fits less well. Roughness is
// measured with the tile shrunk to this many pixels per side.
#define CHOICE_ROUGHNESS 0.05
#define CHOICE_ROUGHNESS_SIZE 4

// Extra weight for the error in average brightness. At 0, matching only follows
// the edges and the shading of flat surfaces is lost. Too high blurs the edges.
#define MEAN_WEIGHT 4

// Brings out edges by exaggerating the difference from the surrounding average by
// this much. 0 turns it off. Higher is crisper, but still tiles flicker more when
// their surroundings change.
#define EDGE_BOOST 2
#define EDGE_RADIUS 6     // for 320 columns, scaled up for finer grids

// Brightness is handled as integers in units of 1/16. The average brightness of
// the 6572 frames is finer than 256 levels, so comparing whole levels would leave
// far fewer frames to choose from.
#define LUMA_SCALE 16
#define LUMA_MAX (255 * LUMA_SCALE)

// Positions whose brightness changes by less than this keep their old value.
// Sharpened values wobble a little whenever something nearby moves, and without
// this even still tiles would keep switching frames.
#define HOLD_LEVEL 6

// When the layout is compared too, the same block rarely comes up twice, which is
// slow. So brightness is rounded to this step.
#define BLOCK_LUMA_STEP (8 * LUMA_SCALE)

// Penalty for rough texture inside a tile that layout matching cannot see.
#define BLOCK_ROUGHNESS 0.1
#define BLOCK_ROUGHNESS_SIZE 8

typedef struct
{
    uint16_t pixels[MAX_FEATURE];   // brightness at block size, top to bottom
    int sum;
    int penalty;                // for rough texture, in FindBestFrame's error units
    uint16_t frame;
} feature_t;

// The same blocks come up picture after picture, so remember the results.
#define CACHE_BITS 20
#define CACHE_SIZE (1 << CACHE_BITS)

typedef struct
{
    uint16_t pixels[MAX_FEATURE];
    uint16_t frame;
    boolean valid;
} cache_entry_t;

static feature_t *features;      // for matching layouts, in ascending order of sum
static int num_features;

// Values for the current resolution
static const mosaic_mode_t *mode = &modes[DEFAULT_MODE];
static int grid_w, grid_h;      // tiles * block
static boolean mode_changed;
int mosaic_mode = DEFAULT_MODE;
static cache_entry_t cache[CACHE_SIZE];

// Brightness -> candidate frames, darkest first
static uint16_t choices[NUM_CHOICE_SETS][256][MAX_CHOICES];
static uint16_t blue_noise[BLUE_SIZE][BLUE_SIZE];   // 0 ~ BLUE_SIZE^2 - 1
static uint16_t chosen_luma[MAX_GRID];   // the brightness last used at each position

static GLuint mosaic_shader_program;
static GLint lod_uniform, view_uniform, full_lod_uniform;
static GLuint atlas_texture;
static GLuint index_texture;
static GLuint quad_vao, quad_vbo;
static uint16_t frame_index_buffer[MAX_GRID];

static const char *vertex_src =
"#version 330 core\n"
"layout(location=0) in vec2 pos;\n"
"out vec2 uv;\n"
"void main(){ uv = pos*0.5+0.5; gl_Position = vec4(pos,0.0,1.0); }\n";

static const char *fragment_src =
"#version 330 core\n"
"in vec2 uv;\n"
"out vec4 fragColor;\n"
"uniform usampler2D indexTex;\n"
"uniform sampler2DArray atlas;\n"
"uniform float lod;\n"
"uniform vec4 view;\n"        // top left and size of the visible area, (0,0,1,1) for all
"uniform usampler2D slots;\n"  // frame number -> full-size layer + 1, or 0 if missing
"uniform sampler2DArray fullFrames;\n"
"uniform float fullLod;\n"
"void main(){\n"
"    ivec2 grid = textureSize(indexTex, 0);\n"
"    vec2 coord = (view.xy + vec2(uv.x, 1.0 - uv.y) * view.zw) * vec2(grid);\n"
"    ivec2 cell = clamp(ivec2(floor(coord)), ivec2(0), grid - 1);\n"
"    vec2 local = clamp(coord - vec2(cell), 0.0, 1.0);\n"
"    int frame = int(texelFetch(indexTex, cell, 0).r);\n"
"    if (fullLod >= 0.0) {\n"
"        uint slot = texelFetch(slots, ivec2(frame % 256, frame / 256), 0).r;\n"
"        if (slot > 0u) {\n"
"            float gray = textureLod(fullFrames, vec3(local, slot - 1u), fullLod).r;\n"
"            fragColor = vec4(vec3(gray), 1.0);\n"
"            return;\n"
"        }\n"
"    }\n"
"    int tiles = textureSize(atlas, 0).x / 32;\n"
"    int number = frame % (tiles * tiles);\n"
     // Stay half a texel of the current mip level inside, so that
     // neighbouring tiles do not bleed in.
"    float margin = 0.5 * exp2(ceil(lod)) / 32.0;\n"
     // The small tiles are stored bottom row first.
"    local = clamp(vec2(local.x, 1.0 - local.y), margin, 1.0 - margin);\n"
"    vec2 tile = vec2(number % tiles, number / tiles);\n"
"    vec3 texCoord = vec3((tile + local) / float(tiles), frame / (tiles * tiles));\n"
"    fragColor = vec4(textureLod(atlas, texCoord, lod).rgb, 1.0);\n"
"}\n";

static void CheckGL(const char *what)
{
    GLenum error = glGetError();

    if (error != GL_NO_ERROR)
    {
        I_Error("Mosaic: %s failed (OpenGL error 0x%04x)", what, error);
    }
}

static GLuint CompileShader(GLenum type, const char *src)
{
    GLuint shader = glCreateShader(type);
    GLint ok;

    glShaderSource(shader, 1, &src, NULL);
    glCompileShader(shader);

    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok)
    {
        char log[512];
        glGetShaderInfoLog(shader, sizeof(log), NULL, log);
        I_Error("Mosaic: shader compile failed: %s", log);
    }
    return shader;
}

static void InitShaderProgram(void)
{
    GLuint vs = CompileShader(GL_VERTEX_SHADER, vertex_src);
    GLuint fs = CompileShader(GL_FRAGMENT_SHADER, fragment_src);
    GLint ok;

    mosaic_shader_program = glCreateProgram();
    glAttachShader(mosaic_shader_program, vs);
    glAttachShader(mosaic_shader_program, fs);
    glLinkProgram(mosaic_shader_program);

    glGetProgramiv(mosaic_shader_program, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        char log[512];
        glGetProgramInfoLog(mosaic_shader_program, sizeof(log), NULL, log);
        I_Error("Mosaic: shader link failed: %s", log);
    }

    glDeleteShader(vs);
    glDeleteShader(fs);

    lod_uniform = glGetUniformLocation(mosaic_shader_program, "lod");
    view_uniform = glGetUniformLocation(mosaic_shader_program, "view");
    full_lod_uniform = glGetUniformLocation(mosaic_shader_program, "fullLod");

    glUseProgram(mosaic_shader_program);
    glUniform1i(glGetUniformLocation(mosaic_shader_program, "indexTex"), 0);
    glUniform1i(glGetUniformLocation(mosaic_shader_program, "atlas"), 1);
    glUniform1i(glGetUniformLocation(mosaic_shader_program, "slots"), 2);
    glUniform1i(glGetUniformLocation(mosaic_shader_program, "fullFrames"), 3);
    glUseProgram(0);
}

static void InitQuad(void)
{
    static const float verts[] = {
        -1,-1,  1,-1,  1, 1,
        -1,-1,  1, 1, -1, 1,
    };

    glGenVertexArrays(1, &quad_vao);
    glGenBuffers(1, &quad_vbo);
    glBindVertexArray(quad_vao);
    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2*sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

// SDL does not restore GL_UNPACK_ROW_LENGTH after uploading a texture. That would
// break the row spacing of our buffers, so reset it before uploading.
static void ResetUnpackState(void)
{
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
}

// Called again whenever the resolution changes.
static void InitIndexTexture(void)
{
    if (index_texture == 0)
    {
        glGenTextures(1, &index_texture);
    }
    glBindTexture(GL_TEXTURE_2D, index_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R16UI, mode->tiles_w, mode->tiles_h, 0,
                 GL_RED_INTEGER, GL_UNSIGNED_SHORT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    CheckGL("index texture creation");
}

// Looks in the current directory, then next to the executable. Returns the whole
// file.
static byte *LoadFile(const char *filename, long *size)
{
    FILE *f = fopen(filename, "rb");
    byte *data;

    if (f == NULL)
    {
        char *base = SDL_GetBasePath();

        if (base != NULL)
        {
            char path[1024];
            SDL_snprintf(path, sizeof(path), "%s%s", base, filename);
            f = fopen(path, "rb");
            SDL_free(base);
        }
    }

    if (f == NULL)
    {
        return NULL;
    }

    fseek(f, 0, SEEK_END);
    *size = ftell(f);
    fseek(f, 0, SEEK_SET);

    data = *size > 0 ? malloc(*size) : NULL;
    if (data != NULL && fread(data, 1, *size, f) != (size_t) *size)
    {
        free(data);
        data = NULL;
    }
    fclose(f);
    return data;
}

// Reads the file made by make_bin.py: 32x32 RGB tiles in frame order, each stored
// bottom row first.
static byte *LoadTiles(int *num_frames)
{
    static const char filename[] = "badapple_atlas.bin";
    long size = 0;
    byte *data = LoadFile(filename, &size);

    if (data == NULL)
    {
        I_Error("Mosaic: could not read %s next to the game", filename);
    }

    if (size % TILE_BYTES != 0 || size / TILE_BYTES > 65536)
    {
        I_Error("Mosaic: %s has an unexpected size (%ld bytes)",
                filename, size);
    }

    *num_frames = size / TILE_BYTES;
    return data;
}

static void InitAtlas(const byte *tiles, int num_frames)
{
    const int row_bytes = TILE_SIZE * 3;
    int layers = (num_frames + TILES_PER_LAYER - 1) / TILES_PER_LAYER;
    size_t layer_bytes = (size_t) ATLAS_SIZE * ATLAS_SIZE * 3;
    byte *atlas = calloc(layers, layer_bytes);
    int i, y;

    if (atlas == NULL)
    {
        I_Error("Mosaic: out of memory building the frame atlas");
    }

    for (i = 0; i < num_frames; i++)
    {
        int slot = i % TILES_PER_LAYER;
        byte *dest = atlas + (i / TILES_PER_LAYER) * layer_bytes
                   + (size_t) (slot / ATLAS_TILES) * TILE_SIZE * ATLAS_SIZE * 3
                   + (slot % ATLAS_TILES) * row_bytes;

        for (y = 0; y < TILE_SIZE; y++)
        {
            memcpy(dest + (size_t) y * ATLAS_SIZE * 3,
                   tiles + (size_t) i * TILE_BYTES + y * row_bytes, row_bytes);
        }
    }

    glGenTextures(1, &atlas_texture);
    glBindTexture(GL_TEXTURE_2D_ARRAY, atlas_texture);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_LEVEL, ATLAS_MAX_LOD);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER,
                    GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGB8,
                 ATLAS_SIZE, ATLAS_SIZE, layers, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, atlas);
    CheckGL("frame atlas upload");
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    CheckGL("frame atlas mipmap generation");
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

    free(atlas);
}

static int CompareFeatures(const void *a, const void *b)
{
    const feature_t *fa = a, *fb = b;

    if (fa->sum != fb->sum)
    {
        return fa->sum - fb->sum;
    }
    return fa->frame - fb->frame;
}

// Mean squared error between the tile shrunk to size x size and to block size: how
// rough the texture is that matching cannot see.
static double TileRoughness(const byte *tile, const uint16_t *feature,
                            int block, int size)
{
    const int cell = TILE_SIZE / size;
    double total = 0;
    int x, y, u, v;

    for (y = 0; y < size; y++)
    {
        int row = block - 1 - y * block / size;

        for (x = 0; x < size; x++)
        {
            int sum = 0;
            double d;

            for (v = 0; v < cell; v++)
            {
                for (u = 0; u < cell; u++)
                {
                    const byte *px = tile
                        + ((y * cell + v) * TILE_SIZE + x * cell + u) * 3;
                    sum += px[0] + px[1] + px[2];
                }
            }

            d = sum / (cell * cell * 3.0)
              - feature[row * block + x * block / size]
                / (double) LUMA_SCALE;
            total += d * d;
        }
    }

    return total / (size * size);
}

static feature_t *BuildFeatures(const byte *tiles, int num_frames,
                                int block, double roughness,
                                int roughness_size)
{
    const int size = block * block;
    const int cell = TILE_SIZE / block;
    feature_t *table;
    int i, x, y;

    table = calloc(num_frames, sizeof(*table));
    if (table == NULL)
    {
        I_Error("Mosaic: out of memory building the frame table");
    }

    for (i = 0; i < num_frames; i++)
    {
        const byte *tile = tiles + (size_t) i * TILE_BYTES;
        int totals[MAX_FEATURE] = { 0 };

        for (y = 0; y < TILE_SIZE; y++)
        {
            int row = block - 1 - y / cell;  // tiles are stored bottom row first

            for (x = 0; x < TILE_SIZE; x++)
            {
                const byte *px = tile + (y * TILE_SIZE + x) * 3;
                totals[row * block + x / cell] += px[0] + px[1] + px[2];
            }
        }

        for (x = 0; x < size; x++)
        {
            const int samples = cell * cell * 3;
            table[i].pixels[x] = (totals[x] * LUMA_SCALE + samples / 2)
                                  / samples;
            table[i].sum += table[i].pixels[x];
        }
        table[i].penalty = (int) (size * size
            * LUMA_SCALE * LUMA_SCALE * roughness
            * TileRoughness(tile, table[i].pixels, block, roughness_size) + 0.5);
        table[i].frame = i;
    }

    qsort(table, num_frames, sizeof(*table), CompareFeatures);
    return table;
}

static const feature_t *choice_features;
static int choice_luma;

static int64_t ChoiceCost(const feature_t *f)
{
    int64_t d = f->pixels[0] - choice_luma;
    return d * d + f->penalty;
}

static int CompareChoices(const void *a, const void *b)
{
    const uint16_t fa = *(const uint16_t *) a, fb = *(const uint16_t *) b;
    int64_t ca = ChoiceCost(&choice_features[fa]);
    int64_t cb = ChoiceCost(&choice_features[fb]);

    return ca != cb ? (ca < cb ? -1 : 1) : fa - fb;
}

static int CompareChoiceLuma(const void *a, const void *b)
{
    const uint16_t fa = *(const uint16_t *) a, fb = *(const uint16_t *) b;
    int d = choice_features[fa].pixels[0] - choice_features[fb].pixels[0];

    return d != 0 ? d : fa - fb;
}

// Picks frames that are close and smooth for every brightness.
//
// If the smooth frames lie mostly to one side, the average brightness of the set
// misses the target. So sets are made for a range of targets, and the one whose
// average is closest to the wanted brightness is used.
static void InitChoices(const byte *tiles, int num_frames)
{
    enum { MARGIN = 32, TARGETS = 256 + 2 * MARGIN };
    static uint16_t best[TARGETS][MAX_CHOICES];
    static int means[NUM_CHOICE_SETS][TARGETS];
    feature_t *table = BuildFeatures(tiles, num_frames, 1, CHOICE_ROUGHNESS,
                                     CHOICE_ROUGHNESS_SIZE);
    uint16_t *sorted = malloc(num_frames * sizeof(*sorted));
    int i, target, luma, set;

    if (sorted == NULL)
    {
        I_Error("Mosaic: out of memory choosing frames");
    }
    for (i = 0; i < num_frames; i++)
    {
        sorted[i] = i;
    }

    choice_features = table;
    for (target = 0; target < TARGETS; target++)
    {
        int sum = 0;

        choice_luma = (target - MARGIN) * LUMA_SCALE;
        qsort(sorted, num_frames, sizeof(*sorted), CompareChoices);

        for (i = 0, set = NUM_CHOICE_SETS - 1; i < MAX_CHOICES; i++)
        {
            best[target][i] = sorted[i % num_frames];
            sum += table[best[target][i]].pixels[0];
            if (set >= 0 && i + 1 == choice_sets[set].count)
            {
                means[set--][target] = sum / (i + 1);
            }
        }
    }

    for (set = 0; set < NUM_CHOICE_SETS; set++)
    {
        const int count = choice_sets[set].count;

        for (luma = 0; luma < 256; luma++)
        {
            uint16_t *out = choices[set][luma];
            int chosen = luma + MARGIN;

            for (target = 0; target < TARGETS; target++)
            {
                if (abs(means[set][target] - luma * LUMA_SCALE)
                  < abs(means[set][chosen] - luma * LUMA_SCALE))
                {
                    chosen = target;
                }
            }

            memcpy(out, best[chosen], count * sizeof(*out));
            qsort(out, count, sizeof(*out), CompareChoiceLuma);
            for (i = 0; i < count; i++)
            {
                out[i] = table[out[i]].frame;
            }
        }
    }

    free(sorted);
    free(table);
}

// Updates how crowded the surroundings are after setting or clearing a point.
static void AddBluePoint(float *crowd, int point, float sign)
{
    const int px = point % BLUE_SIZE, py = point / BLUE_SIZE;
    int x, y;

    for (y = -6; y <= 6; y++)
    {
        for (x = -6; x <= 6; x++)
        {
            crowd[((py + y + BLUE_SIZE) % BLUE_SIZE) * BLUE_SIZE
                  + (px + x + BLUE_SIZE) % BLUE_SIZE]
                += sign * expf(-(x * x + y * y) / 4.5f);
        }
    }
}

// The most crowded of the set points if set is true, else the emptiest free spot.
static int FindBluePoint(const float *crowd, const boolean *used, boolean set)
{
    int i, best = -1;

    for (i = 0; i < BLUE_SIZE * BLUE_SIZE; i++)
    {
        if (used[i] == set
         && (best < 0 || (set ? crowd[i] > crowd[best]
                              : crowd[i] < crowd[best])))
        {
            best = i;
        }
    }
    return best;
}

// Generates blue noise with the void-and-cluster method. With the candidates sorted
// by brightness, picking them by this rank keeps bright frames from clumping
// together, and dark ones too.
static void InitBlueNoise(void)
{
    enum { POINTS = BLUE_SIZE * BLUE_SIZE, START = POINTS / 10 };
    static float crowd[POINTS], crowd2[POINTS];
    static boolean used[POINTS], used2[POINTS];
    uint16_t *rank = &blue_noise[0][0];
    uint32_t state = 1;
    int i, from, to;

    for (i = 0; i < START; )
    {
        int point;

        state = state * 1664525u + 1013904223u;
        point = (state >> 16) % POINTS;
        if (!used[point])
        {
            used[point] = true;
            AddBluePoint(crowd, point, 1);
            i++;
        }
    }

    // Keep moving clustered points into voids until there is nothing to move.
    for (i = 0; i < POINTS; i++)
    {
        from = FindBluePoint(crowd, used, true);
        used[from] = false;
        AddBluePoint(crowd, from, -1);
        to = FindBluePoint(crowd, used, false);
        used[to] = true;
        AddBluePoint(crowd, to, 1);
        if (from == to) break;
    }

    memcpy(crowd2, crowd, sizeof(crowd));
    memcpy(used2, used, sizeof(used));
    for (i = START - 1; i >= 0; i--)
    {
        from = FindBluePoint(crowd2, used2, true);
        used2[from] = false;
        AddBluePoint(crowd2, from, -1);
        rank[from] = i;
    }
    for (i = START; i < POINTS; i++)
    {
        to = FindBluePoint(crowd, used, false);
        used[to] = true;
        AddBluePoint(crowd, to, 1);
        rank[to] = i;
    }
}

#define MAX_SPAN 4

typedef struct
{
    int first;
    int weights[MAX_SPAN];
} span_t;

static span_t columns[MAX_GRID_W], rows[MAX_GRID_H];

static void InitSpans(span_t *spans, int in_size, int out_size)
{
    int i, k;

    for (i = 0; i < out_size; i++)
    {
        double start = (double) i * in_size / out_size;
        double end = (double) (i + 1) * in_size / out_size;
        int first = (int) start;
        int used = 0, largest = 0;

        if (first > in_size - MAX_SPAN) first = in_size - MAX_SPAN;
        spans[i].first = first;

        for (k = 0; k < MAX_SPAN; k++)
        {
            double low = start > first + k ? start : first + k;
            double high = end < first + k + 1 ? end : first + k + 1;
            double part = high > low ? (high - low) / (end - start) : 0;

            spans[i].weights[k] = (int) (part * 256 + 0.5);
            used += spans[i].weights[k];
            if (spans[i].weights[k] > spans[i].weights[largest]) largest = k;
        }

        if (used < 250 || used > 262)
        {
            I_Error("Mosaic: %d pixels do not fit in %d tiles",
                    in_size, out_size);
        }
        spans[i].weights[largest] += 256 - used;
    }
}

// Sets up the grid and clears the remembered results to suit mosaic_mode.
static void ApplyMode(void)
{
    if (mosaic_mode < 0 || mosaic_mode >= NUM_MODES)
    {
        mosaic_mode = DEFAULT_MODE;
    }

    mode = &modes[mosaic_mode];
    grid_w = mode->tiles_w * mode->block;
    grid_h = mode->tiles_h * mode->block;
    mode_changed = true;

    memset(cache, 0, sizeof(cache));
    memset(chosen_luma, 0xff, sizeof(chosen_luma));
    InitSpans(columns, RENDERWIDTH, grid_w);
    InitSpans(rows, RENDERHEIGHT, grid_h);
}

void Mosaic_Init(void)
{
    byte *tiles = LoadTiles(&num_features);

    features = BuildFeatures(tiles, num_features, MAX_BLOCK, BLOCK_ROUGHNESS,
                             BLOCK_ROUGHNESS_SIZE);
    InitChoices(tiles, num_features);
    InitBlueNoise();

    ApplyMode();
    ResetUnpackState();
    InitShaderProgram();
    InitQuad();
    InitIndexTexture();
    InitAtlas(tiles, num_features);
    CheckGL("initialization");

    free(tiles);
}

void Mosaic_NextMode(void)
{
    mosaic_mode = (mosaic_mode + 1) % NUM_MODES;
    ApplyMode();
    InitIndexTexture();
}

const char *Mosaic_ModeName(void)
{
    return mode->name;
}

float Mosaic_MaxZoom(void)
{
    return mode->tiles_w;   // until one tile fills the screen
}

// Brightness is at most LUMA_MAX, so differences fit in 16 bits and the sum over
// four cells in 32.
static int SquaredError(const uint16_t *a, const uint16_t *b)
{
#ifdef __SSE2__
    __m128i d = _mm_sub_epi16(_mm_loadl_epi64((const __m128i *) a),
                              _mm_loadl_epi64((const __m128i *) b));

    d = _mm_madd_epi16(d, d);
    return _mm_cvtsi128_si32(d) + _mm_cvtsi128_si32(_mm_shuffle_epi32(d, 1));
#else
    int error = 0;
    int i;

    for (i = 0; i < MAX_FEATURE; i++)
    {
        int d = a[i] - b[i];
        error += d * d;
    }
    return error;
#endif
}

// Finds the exact frame with the smallest error. With D as the difference between
// the brightness sums:
//
//   error = cells * (sum of squared pixel errors) + MEAN_WEIGHT * D^2 + penalty
//
// By the Cauchy-Schwarz inequality, cells * (sum of squared errors) >= D^2, so the
// error is at least (1 + MEAN_WEIGHT) * D^2. The search widens in both directions
// from the closest brightness sum, and stops once this bound reaches the smallest
// error so far.
static uint16_t FindBestFrame(const uint16_t *pixels, int sum)
{
    int low = 0, high = num_features;
    int left, right;
    int64_t best_error = INT64_MAX;
    int best = 0;

    while (low < high)
    {
        int mid = (low + high) / 2;

        if (features[mid].sum < sum)
            low = mid + 1;
        else
            high = mid;
    }

    left = low - 1;
    right = low;

    while (left >= 0 || right < num_features)
    {
        int dl = left >= 0 ? sum - features[left].sum : INT_MAX;
        int dr = right < num_features ? features[right].sum - sum : INT_MAX;
        int64_t distance = dl < dr ? dl : dr;
        int candidate = dl < dr ? left-- : right++;
        int64_t error;

        if ((1 + MEAN_WEIGHT) * distance * distance >= best_error)
        {
            break;
        }

        error = (int64_t) MAX_FEATURE
                * SquaredError(pixels, features[candidate].pixels)
              + MEAN_WEIGHT * distance * distance
              + features[candidate].penalty;

        if (error < best_error)
        {
            best_error = error;
            best = candidate;
        }
    }

    return features[best].frame;
}

static uint16_t LookupFrame(const uint16_t *pixels, int sum)
{
    cache_entry_t *entry;
    uint32_t hash = 2166136261u;
    int i;

    for (i = 0; i < MAX_FEATURE; i++)
    {
        hash = (hash ^ pixels[i]) * 16777619u;
    }
    // Rounded brightness leaves the low bits poorly mixed, so use the high ones.
    hash = (hash ^ (hash >> 15)) * 2654435769u;
    entry = &cache[hash >> (32 - CACHE_BITS)];

    if (!entry->valid || memcmp(entry->pixels, pixels, sizeof(entry->pixels)) != 0)
    {
        memcpy(entry->pixels, pixels, sizeof(entry->pixels));
        entry->frame = FindBestFrame(pixels, sum);
        entry->valid = true;
    }
    return entry->frame;
}

// Moving average of width 2 * radius + 1. Beyond the borders, the edge value
// repeats.
static void BlurLine(const int *in, int *out, int length, int stride,
                     int radius)
{
    int sum = in[0] * (radius + 1);
    int i;

    for (i = 1; i <= radius; i++)
    {
        sum += in[i * stride];
    }

    for (i = 0; i < length; i++)
    {
        int next = i + radius + 1;
        int prev = i - radius;

        out[i * stride] = sum / (2 * radius + 1);
        sum += in[(next < length ? next : length - 1) * stride]
             - in[(prev > 0 ? prev : 0) * stride];
    }
}

// Scales the brightness of the Doom screen to the grid by area averaging. The
// result is multiplied by 256.
static void ResampleLuma(const pixel_t *screen, const byte *luma, int *out)
{
    static int wide[RENDERHEIGHT][MAX_GRID_W];
    int x, y;

    for (y = 0; y < RENDERHEIGHT; y++)
    {
        const pixel_t *line = screen + y * RENDERWIDTH;

        for (x = 0; x < grid_w; x++)
        {
            const pixel_t *src = line + columns[x].first;
            const int *w = columns[x].weights;

            wide[y][x] = luma[src[0]] * w[0] + luma[src[1]] * w[1]
                       + luma[src[2]] * w[2] + luma[src[3]] * w[3];
        }
    }

    for (y = 0; y < grid_h; y++)
    {
        const int (*src)[MAX_GRID_W] = (const int (*)[MAX_GRID_W]) wide + rows[y].first;
        const int *w = rows[y].weights;

        for (x = 0; x < grid_w; x++)
        {
            out[y * grid_w + x] = (src[0][x] * w[0] + src[1][x] * w[1]
                                 + src[2][x] * w[2] + src[3][x] * w[3]) / 256;
        }
    }
}

// Exaggerates how much brighter or darker a cell is than its surroundings. in is
// brightness multiplied by 256.
static void SharpenLuma(const int *in, uint16_t *out)
{
    static int blurred[MAX_GRID];
    static int temp[MAX_GRID];
    static int held[MAX_GRID];
    const int radius = EDGE_RADIUS * grid_w / 320;
    int i, pass;

    // Three passes of a moving average come close to a Gaussian blur.
    for (pass = 0; pass < 3; pass++)
    {
        const int *src = pass == 0 ? in : blurred;

        for (i = 0; i < grid_h; i++)
        {
            BlurLine(src + i * grid_w, temp + i * grid_w, grid_w, 1, radius);
        }
        for (i = 0; i < grid_w; i++)
        {
            BlurLine(temp + i, blurred + i, grid_h, grid_w, radius);
        }
    }

    for (i = 0; i < grid_w * grid_h; i++)
    {
        int value = in[i] * LUMA_SCALE / 256;

        value += (int) (EDGE_BOOST * (value - blurred[i] * LUMA_SCALE / 256));
        if (value < 0) value = 0;
        if (value > LUMA_MAX) value = LUMA_MAX;

        if (mode_changed || abs(value - held[i]) > HOLD_LEVEL * LUMA_SCALE)
        {
            held[i] = value;
        }

        out[i] = held[i];
    }
    mode_changed = false;
}

// Chooses a candidate set for each position and one frame from it. Positions whose
// brightness has not changed are left alone: checking for edges again whenever a
// neighbour changes would make still tiles flicker between sets.
static void ChooseFrames(const uint16_t *luma)
{
    int x, y;

    for (y = 0; y < grid_h; y++)
    {
        for (x = 0; x < grid_w; x++)
        {
            const int i = y * grid_w + x;
            const int value = luma[i];
            int level = (value + LUMA_SCALE / 2) / LUMA_SCALE;
            int edge = 0, set = 0;

            if (value == chosen_luma[i])
            {
                continue;
            }
            chosen_luma[i] = value;

            if (x > 0) edge = abs(value - luma[i - 1]);
            if (x < grid_w - 1) edge = MAX(edge, abs(value - luma[i + 1]));
            if (y > 0) edge = MAX(edge, abs(value - luma[i - grid_w]));
            if (y < grid_h - 1) edge = MAX(edge, abs(value - luma[i + grid_w]));

            while (set < NUM_CHOICE_SETS - 1
                && edge > choice_sets[set + 1].edge * LUMA_SCALE)
            {
                set++;
            }

            frame_index_buffer[i] = choices[set][level]
                [blue_noise[y % BLUE_SIZE][x % BLUE_SIZE]
                 * choice_sets[set].count / (BLUE_SIZE * BLUE_SIZE)];
        }
    }
}

void Mosaic_ProcessFrame(const pixel_t *screen, const SDL_Color *palette)
{
    static int resampled[MAX_GRID];
    static uint16_t sharpened[MAX_GRID];
    byte luma[256];
    int i, bx, by, x, y;

    for (i = 0; i < 256; i++)
    {
        double value = (0.299 * palette[i].r + 0.587 * palette[i].g
                      + 0.114 * palette[i].b) / 255;
        luma[i] = (byte) (255 * pow(value > 1 ? 1 : value, LUMA_GAMMA) + 0.5);
    }

    ResampleLuma(screen, luma, resampled);
    SharpenLuma(resampled, sharpened);

    if (mode->block == 1)
    {
        ChooseFrames(sharpened);
        return;
    }

    for (by = 0; by < mode->tiles_h; by++)
    {
        for (bx = 0; bx < mode->tiles_w; bx++)
        {
            const uint16_t *src = sharpened
                                + by * mode->block * grid_w
                                + bx * mode->block;
            uint16_t block[MAX_FEATURE] = { 0 };
            int sum = 0;

            for (y = 0; y < mode->block; y++)
            {
                for (x = 0; x < mode->block; x++)
                {
                    int value = (src[y * grid_w + x] + BLOCK_LUMA_STEP / 2)
                              / BLOCK_LUMA_STEP * BLOCK_LUMA_STEP;
                    if (value > LUMA_MAX) value = LUMA_MAX;
                    block[y * mode->block + x] = value;
                    sum += value;
                }
            }

            frame_index_buffer[by * mode->tiles_w + bx] = LookupFrame(block, sum);
        }
    }
}

// Full-size frames for zooming in. All 6572 would take 1.1 GB unpacked, so they
// stay compressed in memory, and only the visible ones are unpacked and uploaded
// to the GPU.
#define FULL_SLOTS 1024       // how many can be loaded at once, about 240 MB with mips
#define FULL_LEVELS 5
#define FULL_MIN_TILE 40      // used once a tile is wider than this on screen, in pixels
#define FULL_BUDGET_MS 6.0    // time to spend unpacking new frames per picture drawn

typedef struct
{
    int frame;
    int distance;             // squared distance from the centre of the view, in cells
} missing_t;

static byte *full_data;
static const uint32_t *full_offsets;
static int full_w, full_h;
static GLuint full_texture, slot_texture;
static uint16_t full_slot[65536];         // frame -> layer + 1
static int slot_frame[FULL_SLOTS];
static unsigned int slot_used[FULL_SLOTS];
static unsigned int full_clock;

// Reads the file made by make_frames.py once, on the first zoom. Without it, the
// 32x32 tiles are enlarged as they are.
static boolean InitFullFrames(void)
{
    static boolean tried;
    uint32_t header[3];
    long size = 0;
    int level;

    if (tried)
    {
        return full_data != NULL;
    }
    tried = true;

    full_data = LoadFile("badapple_frames.bin", &size);
    if (full_data == NULL)
    {
        printf("Mosaic: no badapple_frames.bin, zooming the small tiles\n");
        return false;
    }

    if (size > 20)
    {
        memcpy(header, full_data + 8, sizeof(header));
    }
    if (size <= 20 || memcmp(full_data, "BAFRAMES", 8) != 0
     || header[0] != (uint32_t) num_features
     || size < 20 + 4 * ((long) header[0] + 1)
     || ((const uint32_t *) (full_data + 20))[header[0]] != (uint32_t) size
     || header[1] < 16 || header[1] > 2048
     || header[2] < 16 || header[2] > 2048)
    {
        printf("Mosaic: badapple_frames.bin does not match the atlas\n");
        free(full_data);
        full_data = NULL;
        return false;
    }

    full_w = header[1];
    full_h = header[2];
    full_offsets = (const uint32_t *) (full_data + 20);

    glGenTextures(1, &full_texture);
    glBindTexture(GL_TEXTURE_2D_ARRAY, full_texture);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_LEVEL, FULL_LEVELS - 1);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER,
                    GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    for (level = 0; level < FULL_LEVELS; level++)
    {
        glTexImage3D(GL_TEXTURE_2D_ARRAY, level, GL_R8,
                     full_w >> level, full_h >> level, FULL_SLOTS, 0,
                     GL_RED, GL_UNSIGNED_BYTE, NULL);
    }
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

    glGenTextures(1, &slot_texture);
    glBindTexture(GL_TEXTURE_2D, slot_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R16UI, 256, 256, 0,
                 GL_RED_INTEGER, GL_UNSIGNED_SHORT, full_slot);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    glBindTexture(GL_TEXTURE_2D, 0);

    if (glGetError() != GL_NO_ERROR)
    {
        printf("Mosaic: not enough video memory for full size frames\n");
        glDeleteTextures(1, &full_texture);
        glDeleteTextures(1, &slot_texture);
        free(full_data);
        full_data = NULL;
        return false;
    }

    memset(slot_frame, -1, sizeof(slot_frame));
    return true;
}

// Unpacks one frame and uploads it to layer slot, including mip levels.
static boolean UploadFullFrame(int frame, int slot)
{
    static byte *pixels;
    png_image image;
    int level, x, y;

    if (pixels == NULL)
    {
        pixels = malloc((size_t) full_w * full_h);
        if (pixels == NULL) return false;
    }

    memset(&image, 0, sizeof(image));
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_memory(&image,
            full_data + full_offsets[frame],
            full_offsets[frame + 1] - full_offsets[frame]))
    {
        return false;
    }
    image.format = PNG_FORMAT_GRAY;
    if (image.width != (unsigned) full_w || image.height != (unsigned) full_h
     || !png_image_finish_read(&image, NULL, pixels, full_w, NULL))
    {
        png_image_free(&image);
        return false;
    }

    for (level = 0; level < FULL_LEVELS; level++)
    {
        const int w = full_w >> level, h = full_h >> level;

        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, level, 0, 0, slot, w, h, 1,
                        GL_RED, GL_UNSIGNED_BYTE, pixels);

        // Halve it within the same buffer. Writing never overtakes reading.
        for (y = 0; y < h / 2; y++)
        {
            const byte *a = pixels + y * 2 * w, *b = a + w;

            for (x = 0; x < w / 2; x++)
            {
                pixels[y * (w / 2) + x] = (a[x * 2] + a[x * 2 + 1]
                                         + b[x * 2] + b[x * 2 + 1] + 2) / 4;
            }
        }
    }
    return true;
}

static int CompareMissing(const void *a, const void *b)
{
    return ((const missing_t *) a)->distance - ((const missing_t *) b)->distance;
}

// Uploads visible frames that are not loaded yet, from the centre outwards, within
// the time limit. The rest continue with the next picture, and show as small
// tiles until then.
static void LoadVisibleFrames(const mosaic_view_t *view)
{
    static missing_t missing[MAX_GRID];
    static unsigned int seen[65536];
    const float size = 1 / view->zoom;
    const Uint64 start = SDL_GetPerformanceCounter();
    int x0 = (int) (view->x * mode->tiles_w);
    int y0 = (int) (view->y * mode->tiles_h);
    int x1 = (int) ((view->x + size) * mode->tiles_w);
    int y1 = (int) ((view->y + size) * mode->tiles_h);
    int count = 0, i, x, y, slot;
    boolean changed = false;

    if (x1 >= mode->tiles_w) x1 = mode->tiles_w - 1;
    if (y1 >= mode->tiles_h) y1 = mode->tiles_h - 1;
    full_clock++;

    for (y = y0; y <= y1; y++)
    {
        for (x = x0; x <= x1; x++)
        {
            int frame = frame_index_buffer[y * mode->tiles_w + x];
            int dx = 2 * x - x0 - x1, dy = 2 * y - y0 - y1;

            if (full_slot[frame] != 0)
            {
                slot_used[full_slot[frame] - 1] = full_clock;
            }
            else if (seen[frame] != full_clock)
            {
                seen[frame] = full_clock;
                missing[count].frame = frame;
                missing[count].distance = dx * dx + dy * dy;
                count++;
            }
        }
    }

    qsort(missing, count, sizeof(*missing), CompareMissing);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D_ARRAY, full_texture);

    for (i = 0; i < count; i++)
    {
        int oldest = 0;

        if ((SDL_GetPerformanceCounter() - start) * 1000.0
              / SDL_GetPerformanceFrequency() > FULL_BUDGET_MS)
        {
            break;
        }

        for (slot = 1; slot < FULL_SLOTS; slot++)
        {
            if (slot_used[slot] < slot_used[oldest]) oldest = slot;
        }
        if (slot_used[oldest] == full_clock
         || !UploadFullFrame(missing[i].frame, oldest))
        {
            break;
        }

        if (slot_frame[oldest] >= 0)
        {
            full_slot[slot_frame[oldest]] = 0;
        }
        slot_frame[oldest] = missing[i].frame;
        slot_used[oldest] = full_clock;
        full_slot[missing[i].frame] = oldest + 1;
        changed = true;
    }

    if (changed)
    {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, slot_texture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256,
                        GL_RED_INTEGER, GL_UNSIGNED_SHORT, full_slot);
    }
}

void Mosaic_RenderComposite(int x, int y, int w, int h,
                            const mosaic_view_t *view)
{
    static const mosaic_view_t whole = { 0, 0, 1 };
    float tile_w, tile_h, lod, full_lod = -1;

    if (view == NULL) view = &whole;

    // Pick the mip level that suits the size of a tile on screen.
    tile_w = (w > 0 ? w : 1) * view->zoom / mode->tiles_w;
    tile_h = (h > 0 ? h : 1) * view->zoom / mode->tiles_h;
    lod = log2f(TILE_SIZE / tile_w);
    if (view->zoom == 1) lod = floorf(lod + 0.5f);
    if (lod < 0) lod = 0;
    if (lod > ATLAS_MAX_LOD) lod = ATLAS_MAX_LOD;

    ResetUnpackState();

    if (view->zoom > 1 && tile_w > FULL_MIN_TILE && InitFullFrames())
    {
        LoadVisibleFrames(view);
        full_lod = log2f(fmaxf(full_w / tile_w, full_h / tile_h));
        if (full_lod < 0) full_lod = 0;
        if (full_lod > FULL_LEVELS - 1) full_lod = FULL_LEVELS - 1;
    }

    glViewport(x, y, w, h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);

    glUseProgram(mosaic_shader_program);
    glUniform1f(lod_uniform, lod);
    glUniform1f(full_lod_uniform, full_lod);
    glUniform4f(view_uniform, view->x, view->y, 1 / view->zoom, 1 / view->zoom);

    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D_ARRAY, full_texture);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, slot_texture);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D_ARRAY, atlas_texture);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, index_texture);

    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, mode->tiles_w, mode->tiles_h,
                    GL_RED_INTEGER, GL_UNSIGNED_SHORT, frame_index_buffer);

    glBindVertexArray(quad_vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // Put things back so the SDL renderer can carry on.
    glBindVertexArray(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
}
