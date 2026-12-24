#include "databaseParser.hpp"

constexpr size_t IMAGE_AREA = 784;
size_t CURRENT_POS = 16;
size_t TOTAL_IMAGES = 60000;
size_t IMAGES_READ = 0;

bool noImagesLeft() {
    if (IMAGES_READ >= TOTAL_IMAGES) {
        std::cerr << "Error: No images left to train on." << std::endl;
        return true;
    }

    return false;
}

uint8_t* getNextImage() {
    if (noImagesLeft()) {
        return nullptr;        
    }

    uint8_t *image = new uint8_t[IMAGE_AREA];

    std::ifstream file("trainingData/train-images-idx3-ubyte", std::ios::binary);

    if (!file) {
        std::cerr << "Failed to open file while in getNextImage()" << std::endl;
    }
    file.seekg(CURRENT_POS, std::ios::beg);

    file.read(reinterpret_cast<char*>(image), 784);     

    CURRENT_POS += IMAGE_AREA;
    IMAGES_READ += 1;

    for (size_t i = 0; i < 784; i++) {
        image[i] = image[i] / 255;
    }

    return image;
}

