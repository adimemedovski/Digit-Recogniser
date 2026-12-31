#include <cstdint>
#include <iostream>
#include <fstream>
#include <iostream>
#include <cstring>
#include <cerrno>

constexpr size_t MAX_PIXEL_INTENSITY = 255;
constexpr size_t IMAGE_AREA = 784;

struct ImageHeader {
    uint32_t magicNumber;
    uint32_t nImages;
    uint32_t nRows;
    uint32_t nCols;  

    ImageHeader() {
        initImageHeader();
    }

    void initImageHeader() {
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

    ~ImageInformation() {
        delete[] digitsRaw;
        delete[] digits;
    }
    
    ImageInformation(const char* trainLabelsFilePath) {
        digitsRaw = new uint8_t[60000 * 784];
        digits    = new size_t[60000];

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
        digits    = new size_t[10000];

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

struct TrainingInformation {
    size_t CURRENT_POS_TRAINING = 16;
    size_t TOTAL_IMAGES_TRAINING = 60000;
    size_t IMAGES_READ_TRAINING = 0;
    const char* filePath;

    TrainingInformation(const char* filePath) {
        this -> filePath = filePath;
    }
    

    bool noImagesLeftTraining() {
        if (IMAGES_READ_TRAINING >= TOTAL_IMAGES_TRAINING) {
            std::cerr << "Error: No images left to train on." << std::endl;
            return true;
        }

        return false;
    }

    double* getNextImageTraining() {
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

        delete[] image;
        return result;
    }
};

struct TestingInformation {
    size_t CURRENT_POS_TESTING = 16;
    size_t TOTAL_IMAGES_TESTING = 10000;
    size_t IMAGES_READ_TESTING = 0;
    const char* filePath;

    TestingInformation(const char* filePath) {
        this -> filePath = filePath;
    }

    bool noImagesLeftTesting() {
        if (IMAGES_READ_TESTING >= TOTAL_IMAGES_TESTING) {
            std::cerr << "Error: No images left to test." << std::endl;
            return true;
        }

        return false;
    }

    double* getNextImageTesting() {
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
        
        delete[] image;
        return result;
    }
};

