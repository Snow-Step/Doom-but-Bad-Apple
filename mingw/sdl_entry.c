// The SDL2main.lib from vcpkg only works with MSVC, so provide the entry point here.
#include "SDL.h"

#undef main

int main(int argc, char **argv)
{
    SDL_SetMainReady();
    return SDL_main(argc, argv);
}
