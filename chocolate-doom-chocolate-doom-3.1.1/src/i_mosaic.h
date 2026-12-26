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

#ifndef I_MOSAIC_H
#define I_MOSAIC_H

#include "SDL.h"
#include "doomtype.h"

// The part of the mosaic to show. x and y are the top left corner, with the whole
// mosaic running from 0 to 1. Width and height are 1 / zoom.
typedef struct
{
    float x, y;
    float zoom;
} mosaic_view_t;

// Index of the tile resolution. Saved in the configuration file.
extern int mosaic_mode;

// Call once, with the GL context current.
void Mosaic_Init(void);

// Picks the most similar frame for every tile of the 640x400 paletted screen.
void Mosaic_ProcessFrame(const pixel_t *screen, const SDL_Color *palette);

// Draws the chosen frames into the (x, y, w, h) area of the window, in pixels from
// the bottom left. Draws all of it if view is NULL.
void Mosaic_RenderComposite(int x, int y, int w, int h,
                            const mosaic_view_t *view);

// Switches to the next tile resolution. The screen has to be processed again
// before drawing.
void Mosaic_NextMode(void);
const char *Mosaic_ModeName(void);

// The zoom at which one tile fills the screen.
float Mosaic_MaxZoom(void);

#endif
