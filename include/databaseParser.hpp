#include <cstdint>
#include <iostream>
#include <fstream>
#include <iostream>
#include <cstring>
#include <cerrno>

constexpr size_t MAX_PIXEL_INTENSITY = 255;

struct ImageHeader {
    uint32_t magicNumber;
    uint32_t nImages;
    uint32_t nRows;
    uint32_t nCols;  

    ImageHeader() {
        initImageHeader();
    }

    void initImageHeader() {
        /*
            This file is failing to open for some reason.
        */
        std::ifstream file("trainingData/train-images-idx3-ubyte", std::ios::binary);

        if (!file) {
            std::cerr << "Failed to open file while calling constructor for ImageHeader()" << std::strerror(errno) << std::endl;
        }

        uint8_t bytes[4];
        file.read(reinterpret_cast<char*>(bytes), 4);

        magicNumber = (uint32_t (bytes[0]) << 24) |
                                  (uint32_t (bytes[1]) << 16) |
                                  (uint32_t (bytes[2]) << 8)  |
                                  (uint32_t (bytes[3]));

        file.read(reinterpret_cast<char*>(bytes), 4);

        nImages = (uint32_t (bytes[0]) << 24) |
                              (uint32_t (bytes[1]) << 16) |
                              (uint32_t (bytes[2]) << 8)  |
                              (uint32_t (bytes[3]));

        file.read(reinterpret_cast<char*>(bytes), 4);
    
        nRows = (uint32_t (bytes[0]) << 24) |
                            (uint32_t (bytes[1]) << 16) |
                            (uint32_t (bytes[2]) << 8)  |
                            (uint32_t (bytes[3]));

        file.read(reinterpret_cast<char*>(bytes), 4);
    
        nCols = (uint32_t (bytes[0]) << 24) |
                            (uint32_t (bytes[1]) << 16) |
                            (uint32_t (bytes[2]) << 8)  |
                            (uint32_t (bytes[3]));
    }
};

struct ImageInformation {
    uint8_t* digitsRaw;      
    size_t* digits;
    
    ImageInformation(const char* trainLabelsFilePath) {
        digitsRaw = new uint8_t[60000 * 784];
        digits = new size_t[60000];

        std::ifstream file(trainLabelsFilePath, std::ios::binary);

        if (!file) {
            std::cerr << "Failed to open file while calling constructor for ImageInformation()" << std::endl;
        }

        file.seekg(8, std::ios::beg);

        file.read(reinterpret_cast<char*>(digitsRaw), 60000 * 784);

        for (size_t i = 0; i < 60000; i++) {
            digits[i] = static_cast<int>(digitsRaw[i]);
        }
    }

    ImageInformation(const char* testLabelsFilePath, bool yes) {
        digitsRaw = new uint8_t[10000 * 784];
        digits = new size_t[10000];

        std::ifstream file(testLabelsFilePath, std::ios::binary);

        if (!file) {
            std::cerr << "Failed to open file while calling constructor for ImageInformation()" << std::endl;
        }

        file.seekg(8, std::ios::beg);

        file.read(reinterpret_cast<char*>(digitsRaw), 10000 * 784);

        for (size_t i = 0; i < 10000; i++) {
            digits[i] = static_cast<int>(digitsRaw[i]);
        }
    }
};

double* getNextImageTraining(const char* filePath);
double* getNextImageTesting(const char* filePath);

bool noImagesLeftTraining();
bool noImagesLeftTesting();
