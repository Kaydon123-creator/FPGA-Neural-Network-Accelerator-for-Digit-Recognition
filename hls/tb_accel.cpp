// Self-checking testbench for the accelerator.
//
// Streams the MNIST test images through HLS_accel() and checks that every
// output score is bit-for-bit identical to the NumPy reference model
// (python/reference.py), then reports the classification accuracy.
//
// Usage: tb_accel [number_of_images]      (default: all 10,000)
// The .bin files are written by python/export_vectors.py.

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "accel.h"

const int TEST_IMAGES = 10000;
const int BATCH = 100;  // images per accelerator call

template <typename T>
static std::vector<T> read_file(const char *name, size_t count) {
    std::vector<T> data(count);
    FILE *file = fopen(name, "rb");
    if (!file || fread(data.data(), sizeof(T), count, file) != count) {
        printf("ERROR: cannot read %s (run `make vectors` first)\n", name);
        exit(1);
    }
    fclose(file);
    return data;
}

int main(int argc, char **argv) {
    const int num_images = argc > 1 ? atoi(argv[1]) : TEST_IMAGES;
    const std::vector<uint8_t> images = read_file<uint8_t>("test_images.bin", TEST_IMAGES * INPUTS);
    const std::vector<uint8_t> labels = read_file<uint8_t>("test_labels.bin", TEST_IMAGES);
    const std::vector<int32_t> expected = read_file<int32_t>("test_scores.bin", TEST_IMAGES * OUTPUTS);

    int wrong_images = 0;
    int correct_predictions = 0;

    for (int first = 0; first < num_images; first += BATCH) {
        const int batch = (num_images - first < BATCH) ? num_images - first : BATCH;
        hls::stream<pixel_beat> in;
        hls::stream<score_beat> out;

        // Send the pixels of the whole batch.
        for (int i = 0; i < batch * INPUTS; ++i) {
            pixel_beat beat;
            beat.data = images[first * INPUTS + i];
            beat.last = (i == batch * INPUTS - 1);
            in.write(beat);
        }

        HLS_accel(in, out, batch);

        // Check the 10 scores of every image against the reference.
        for (int n = 0; n < batch; ++n) {
            const int image = first + n;
            bool image_ok = true;
            int predicted = 0;
            int32_t best_score = 0;

            for (int digit = 0; digit < OUTPUTS; ++digit) {
                const score_beat beat = out.read();
                const int32_t score = beat.data.to_int();
                const int32_t reference = expected[image * OUTPUTS + digit];
                const bool expect_last = (n == batch - 1) && (digit == OUTPUTS - 1);

                if (score != reference || beat.last != expect_last) {
                    if (wrong_images < 10)
                        printf("MISMATCH image %d digit %d: hw=%d ref=%d last=%d\n",
                               image, digit, score, reference, (int)beat.last);
                    image_ok = false;
                }
                if (digit == 0 || score > best_score) {
                    predicted = digit;
                    best_score = score;
                }
            }
            wrong_images += !image_ok;
            correct_predictions += (predicted == labels[image]);
        }

        if (!out.empty()) {
            printf("ERROR: the accelerator sent more scores than expected\n");
            return 1;
        }
    }

    printf("Images checked     : %d\n", num_images);
    printf("Bit-exact vs NumPy : %d / %d\n", num_images - wrong_images, num_images);
    printf("Accuracy           : %.2f %%\n", 100.0 * correct_predictions / num_images);
    printf("%s\n", wrong_images == 0 ? "PASS" : "FAIL");
    return wrong_images == 0 ? 0 : 1;
}
