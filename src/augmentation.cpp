#include "augmentation.hpp"

constexpr size_t IMAGE_SIZE   = 784;
constexpr size_t IMAGE_WIDTH  = 28;
constexpr size_t IMAGE_HEIGHT = 28;


void horizontalTranslation(int hTranslation, double* image) {
    double result[IMAGE_SIZE] = {0};

    for (size_t r = 0; r < IMAGE_HEIGHT; r++) {
        for (size_t c = 0; c < IMAGE_WIDTH; c++) {
            size_t originalIndex = r * IMAGE_WIDTH + c;
            size_t newColumn     = c + hTranslation;
            size_t newIndex      = r * IMAGE_WIDTH + newColumn;

            if (newColumn >= IMAGE_WIDTH || newColumn < 0) {
                result[originalIndex] = image[originalIndex];
                continue;
            }

            result[newIndex] = image[originalIndex];
        }
    }

    for (size_t i = 0; i < IMAGE_SIZE; i++) {
        image[i] = result[i];
    }
}

void verticalTranslation(int vTranslation, double* image) {
    double result[IMAGE_SIZE] = {0};

    for (size_t r = 0; r < IMAGE_HEIGHT; r++) {
        for (size_t c = 0; c < IMAGE_WIDTH; c++) {
            size_t originalIndex = r * IMAGE_WIDTH + c;
            size_t newRow        = r + vTranslation;
            size_t newIndex      = newRow * IMAGE_WIDTH + c;

            if (newRow >= IMAGE_HEIGHT || newRow < 0) {
                result[originalIndex] = image[originalIndex];
                continue;
            }

            result[newIndex] = image[originalIndex];
        }
    }

    for (size_t i = 0; i < IMAGE_SIZE; i++) {
        image[i] = result[i];
    }

}

void rotation(float angle, double* image) {
    return;
}
