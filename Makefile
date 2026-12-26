# Build with MinGW-w64:  mingw32-make -j8        (output goes to dist/)
#                        mingw32-make run        (build and run, needs dist/doom.wad)
#                  mingw32-make clean
SHELL := cmd.exe

ROOT := chocolate-doom-chocolate-doom-3.1.1
SRC  := $(ROOT)/src
OBJ  := obj
DIST := dist
TP   := third_party
EXE  := $(DIST)/chocolate-doom.exe

CC      := gcc
CFLAGS  := -O2 -g -std=gnu99 -Wall -Wno-unknown-pragmas -MMD -MP
CPPFLAGS := -Dmain=SDL_main -Imingw -I$(SRC) -I$(ROOT)/textscreen \
            -I$(ROOT)/opl -I$(ROOT)/pcsound -I$(ROOT)/win32 \
            -I$(TP)/include -I$(TP)/include/SDL2
LDFLAGS := -mwindows -static-libgcc
LDLIBS  := $(addprefix $(TP)/lib/,SDL2_mixer.lib SDL2_net.lib SDL2.lib \
             samplerate.lib libpng16.lib) -lwinmm -lshlwapi

# Leave out standalone programs directly under src/ that the game does not use.
SKIP := d_dedicated.c z_native.c
SRCS := $(filter-out $(addprefix $(SRC)/,$(SKIP)),$(wildcard $(SRC)/*.c)) \
        $(wildcard $(SRC)/doom/*.c) \
        $(filter-out %/txt_example.c,$(wildcard $(ROOT)/textscreen/*.c)) \
        $(filter-out %/examples.c,$(wildcard $(ROOT)/opl/*.c)) \
        $(wildcard $(ROOT)/pcsound/*.c) \
        $(ROOT)/win32/win_opendir.c \
        mingw/sdl_entry.c
OBJS := $(patsubst %.c,$(OBJ)/%.o,$(SRCS))
DLLS := $(patsubst $(TP)/bin/%,$(DIST)/%,$(wildcard $(TP)/bin/*.dll))

.PHONY: all run clean
# Full-size frames for zooming. The game works without them, but enlarges the
# small tiles instead.
FRAMES := $(patsubst $(SRC)/%,$(DIST)/%,$(wildcard $(SRC)/badapple_frames.bin))

all: $(EXE) $(DIST)/badapple_atlas.bin $(FRAMES) $(DLLS)

run: all
	cd $(DIST) && .\chocolate-doom.exe -iwad doom.wad -window -geometry 1280x960

$(EXE): $(OBJS) | $(DIST)
	$(file >$(OBJ)/objs.txt,$(OBJS))
	$(CC) $(LDFLAGS) -o $@ @$(OBJ)/objs.txt $(LDLIBS)

$(OBJ)/%.o: %.c
	@if not exist "$(subst /,\,$(@D))" mkdir "$(subst /,\,$(@D))" 2>nul || ver >nul
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

$(DIST):
	mkdir $@

$(DIST)/badapple_%.bin: $(SRC)/badapple_%.bin | $(DIST)
	copy /y "$(subst /,\,$<)" "$(subst /,\,$@)" >nul

$(DIST)/%.dll: $(TP)/bin/%.dll | $(DIST)
	copy /y "$(subst /,\,$<)" "$(subst /,\,$@)" >nul

# dist/ may contain WADs and saves, so only delete obj/ and the exe.
clean:
	-rmdir /s /q $(OBJ)
	-del /q $(subst /,\,$(EXE))

-include $(OBJS:.o=.d)
