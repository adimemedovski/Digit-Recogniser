#include <cstdint>
#include <fstream>
#include <iostream>

struct ImageHeader {
    uint32_t magicNumber;
    uint32_t nImages;
    uint32_t nRows;
    uint32_t nCols;  
};


void initImageHeader(ImageHeader* imageHeader) {
    std::ifstream file ("train-images-idx3-ubyte", std::ios::binary);

    if (!file) {
        std::cerr << "Failed to open file" << std::endl;
    }


    uint8_t bytes[4];
    file.read(reinterpret_cast<char*>(bytes), 4);

    imageHeader -> magicNumber = (uint32_t (bytes[0]) << 24) |
                              (uint32_t (bytes[1]) << 16) |
                              (uint32_t (bytes[2]) << 8)  |
                              (uint32_t (bytes[3]));


    file.read(reinterpret_cast<char*>(bytes), 4);

    imageHeader -> nImages = (uint32_t (bytes[0]) << 24) |
                          (uint32_t (bytes[1]) << 16) |
                          (uint32_t (bytes[2]) << 8)  |
                          (uint32_t (bytes[3]));


    file.read(reinterpret_cast<char*>(bytes), 4);
    
    imageHeader -> nRows = (uint32_t (bytes[0]) << 24) |
                        (uint32_t (bytes[1]) << 16) |
                        (uint32_t (bytes[2]) << 8)  |
                        (uint32_t (bytes[3]));


    file.read(reinterpret_cast<char*>(bytes), 4);
    
    imageHeader -> nCols = (uint32_t (bytes[0]) << 24) |
                        (uint32_t (bytes[1]) << 16) |
                        (uint32_t (bytes[2]) << 8)  |
                        (uint32_t (bytes[3]));
}

int main(void) {
   
    ImageHeader imageHeader;
    initImageHeader(&imageHeader);

    uint8_t pixels[784];    
    std::ifstream file("train-images-idx3-ubyte", std::ios::binary);
    
    file.seekg(16, std::ios::beg);
    file.read(reinterpret_cast<char*>(pixels), 784);

    /*
        Pixels now contains the image depicting the number 5.

        Before commencing the rest of this data base reader,
        we will first construct the neural network and all the
        utilities needed to do one pass of forward propagation.
    */
}
