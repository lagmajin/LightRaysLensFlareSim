fused_hdr.so: fused.c
	$(CC) -std=c11 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wall -Wextra $< -lm -o $@

ray_bundle.so: ray_bundle.c
	$(CC) -std=c11 -O3 -ffp-contract=off -fno-math-errno -fno-trapping-math -fopenmp-simd -fPIC -shared -Wall -Wextra $< -lm -o $@

.PHONY: native
native: fused_hdr.so ray_bundle.so bokeh.so pupil_native.so

bokeh.so: bokeh.c
	$(CC) -std=c11 -O3 -fno-math-errno -fopenmp -fPIC -shared -Wall -Wextra $< -lm -o $@

pupil_native.so: pupil_render.c
	$(CC) -std=c11 -O3 -ffp-contract=off -fno-math-errno -fopenmp -fPIC -shared -Wall -Wextra $< -lm -o $@
