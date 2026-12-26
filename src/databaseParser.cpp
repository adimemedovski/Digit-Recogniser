#include "databaseParser.hpp"

constexpr size_t IMAGE_AREA = 784;
size_t CURRENT_POS_TRAINING = 16;
size_t TOTAL_IMAGES_TRAINING = 60000;
size_t IMAGES_READ_TRAINING = 0;

size_t CURRENT_POS_TESTING = 16;
size_t TOTAL_IMAGES_TESTING = 10000;
size_t IMAGES_READ_TESTING = 0;

bool noImagesLeftTraining() {
    if (IMAGES_READ_TRAINING >= TOTAL_IMAGES_TRAINING) {
        std::cerr << "Error: No images left to train on." << std::endl;
        return true;
    }

    return false;
}

bool noImagesLeftTesting() {
    if (IMAGES_READ_TESTING >= TOTAL_IMAGES_TESTING) {
        std::cerr << "Error: No images left to test." << std::endl;
        return true;
    }

    return false;
}

/*
    This should return the intensities.
*/
double* getNextImageTraining(const char* filePath) {
    if (noImagesLeftTraining()) {
        return nullptr;        
    }

    uint8_t* image = new uint8_t[IMAGE_AREA];

    std::ifstream file(filePath, std::ios::binary);

    if (!file) {
        std::cerr << "Failed to open file while in getNextImage()" << std::endl;
    }

    file.seekg(CURRENT_POS_TRAINING, std::ios::beg);

    file.read(reinterpret_cast<char*>(image), 784);     

    CURRENT_POS_TRAINING += IMAGE_AREA;
    IMAGES_READ_TRAINING += 1;

    double* result = new double[IMAGE_AREA];

    for (size_t i = 0; i < 784; i++) {
        result[i] = static_cast<float>(image[i]) / 255.0f;
    }

    return result;
}

double* getNextImageTesting(const char* filePath) {
    if (noImagesLeftTesting()) {
        return nullptr;        
    }

    uint8_t* image = new uint8_t[IMAGE_AREA];

    std::ifstream file(filePath, std::ios::binary);

    if (!file) {
        std::cerr << "Failed to open file while in getNextImage()" << std::endl;
    }

    file.seekg(CURRENT_POS_TESTING, std::ios::beg);

    file.read(reinterpret_cast<char*>(image), 784);     

    CURRENT_POS_TESTING += IMAGE_AREA;
    IMAGES_READ_TESTING += 1;

    double* result = new double[IMAGE_AREA];

    for (size_t i = 0; i < 784; i++) {
        result[i] = static_cast<float>(image[i]) / 255.0f;
    }

    return result;
}

