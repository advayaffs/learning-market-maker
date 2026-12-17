CXX ?= g++
FLAGS = -O3 -march=native -std=c++17 -Wall

all: test results

test: tests.cpp dealer.hpp
	$(CXX) $(FLAGS) tests.cpp -o tests && ./tests

results: experiments.cpp dealer.hpp
	mkdir -p results
	$(CXX) $(FLAGS) experiments.cpp -o dealer && ./dealer
	python3 analyse.py > results/summary.txt

.PHONY: all test results
