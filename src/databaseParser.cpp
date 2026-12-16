#include "databaseParser.hpp"

constexpr size_t IMAGE_AREA = 784;
size_t CURRENT_POS = 16;

uint8_t* getNextImage() {
    uint8_t *image = new uint8_t[IMAGE_AREA];

    std::ifstream file("train-images-idx3-ubyte", std::ios::binary);
    file.seekg(CURRENT_POS, std::ios::beg);

    file.read(reinterpret_cast<char*>(image), 784);     

    CURRENT_POS += IMAGE_AREA;

    std::cout << CURRENT_POS << std::endl;

    return image;
}
