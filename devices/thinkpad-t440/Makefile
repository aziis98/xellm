CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -Wall -Wextra -pthread
LDLIBS  = -lm

.PHONY: all clean bench run

all: bin/lfm3

bin/lfm3: lfm3.c
	@mkdir -p bin
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

bench: bin/lfm3
	./bin/lfm3 --bench

run: bin/lfm3
	./bin/lfm3

clean:
	rm -rf bin
