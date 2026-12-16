fused_hdr.so: fused.c
	$(CC) -std=c11 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wall -Wextra $< -lm -o $@
