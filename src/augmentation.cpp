#include "augmentation.hpp"
#include <cmath>

constexpr size_t IMAGE_SIZE   = 784;
constexpr size_t IMAGE_WIDTH  = 28;
constexpr size_t IMAGE_HEIGHT = 28;
constexpr double PI = 3.14159265358979323846;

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
    angle = angle * (PI / 180); 
    double result[IMAGE_SIZE] = {0};

    for (size_t r = 0; r < IMAGE_HEIGHT; r++) {
        for (size_t c = 0; c < IMAGE_WIDTH; c++) {
            size_t newColumn = (c - 13.5) * std::cos(angle) + (r - 13.5) * std::sin(angle) + 13.5; 
            size_t newRow    = -(c - 13.5) * std::sin(angle) + (r - 13.5) * std::cos(angle) + 13.5;

            if (newColumn < 0 || newColumn >= IMAGE_WIDTH) {
                newColumn = c;
            }

            if (newRow < 0 || newRow >= IMAGE_HEIGHT) {
                newRow = r;
            }

            result[r * IMAGE_WIDTH + c] = image[newRow * IMAGE_WIDTH + newColumn];
        }
    }

    for (size_t i = 0; i < IMAGE_SIZE; i++) {
        image[i] = result[i];
    }
}
