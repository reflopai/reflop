# SPDX-License-Identifier: Apache-2.0
# libreflop: the reFLOP C/C++ API.
#   make            build build/libreflop.so and the examples
#   make check      run the examples and tests/guard.cpp against your default paired server
#   make test       API tests that need no server
ROOT := ..
BUILD := build
CFLAGS ?= -O2 -Wall -Wextra -Iinclude
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17 -Iinclude
ifeq ($(shell uname -s),Darwin)
# macOS records a library's install name in programs that link it: make it
# @rpath-relative so the programs find it next to themselves.
GOLDFLAGS := -ldflags=-extldflags=-Wl,-install_name,@rpath/libreflop.so
RPATH := -Wl,-rpath,@loader_path
else
RPATH := -Wl,-rpath,'$$ORIGIN'
endif
LDFLAGS += -L$(BUILD) $(RPATH) -lreflop -lm

all: $(BUILD)/libreflop.so $(BUILD)/matmul $(BUILD)/mlp_forward

$(BUILD)/libreflop.so: $(wildcard go/*.go go/*.c) include/reflop.h
	@mkdir -p $(BUILD)
	cd $(ROOT) && CGO_ENABLED=1 go build -trimpath $(GOLDFLAGS) -buildmode=c-shared -o clib/$(BUILD)/libreflop.so ./clib/go
	rm -f $(BUILD)/libreflop.h  # the public header is include/reflop.h

$(BUILD)/matmul: examples/matmul.c $(BUILD)/libreflop.so
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(BUILD)/mlp_forward: examples/mlp_forward.cpp include/reflop.hpp $(BUILD)/libreflop.so
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

$(BUILD)/test_lasterror: tests/lasterror.c $(BUILD)/libreflop.so
	$(CC) $(CFLAGS) -pthread -o $@ $< $(LDFLAGS) -lpthread

$(BUILD)/test_threads: tests/threads.c $(BUILD)/libreflop.so
	$(CC) $(CFLAGS) -pthread -o $@ $< $(LDFLAGS) -lpthread

$(BUILD)/test_api: tests/api.cpp include/reflop.hpp $(BUILD)/libreflop.so
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

$(BUILD)/test_guard: tests/guard.cpp include/reflop.hpp $(BUILD)/libreflop.so
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

# Links a stub reflop_fetch instead of libreflop.
$(BUILD)/test_hpp_fetch: tests/hpp_fetch.cpp include/reflop.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

test: $(BUILD)/test_lasterror $(BUILD)/test_threads $(BUILD)/test_api $(BUILD)/test_hpp_fetch
	$(BUILD)/test_lasterror
	$(BUILD)/test_threads
	$(BUILD)/test_api
	$(BUILD)/test_hpp_fetch

check: all $(BUILD)/test_guard
	$(BUILD)/matmul
	$(BUILD)/mlp_forward
	$(BUILD)/test_guard

clean:
	rm -rf $(BUILD)

.PHONY: all check test clean
