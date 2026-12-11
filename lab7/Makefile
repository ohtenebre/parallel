NP ?= 4
ARGS ?=
MPICXX := mpic++
MPIRUN := mpiexec --oversubscribe -n ${NP}

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra

TARGET := main.elf
SOURCES := main.cpp

BIN_DIR := bin
SRC_DIR := src

OUT := ${BIN_DIR}/${TARGET}

.PHONY: all clean run help

all: ${OUT}

${OUT}: ${SRC_DIR}/${SOURCES}
	@mkdir -p ${BIN_DIR}
	@${MPICXX} ${CXXFLAGS} ${SRC_DIR}/${SOURCES} -o ${BIN_DIR}/${TARGET}

clean:
	@rm -rf ${BIN_DIR}

run: ${OUT}
	@${MPIRUN} ${BIN_DIR}/${TARGET} ${ARGS}

test: ${OUT}
	@${MPIRUN} ${BIN_DIR}/${TARGET} --test test.txt

help:
	@echo "  make        - компиляция программы"
	@echo "  make clean  - удаление папки c исполняемым файлом"
	@echo "  make run    - запуск программы"
	@echo "  make help   - показать эту справку"
