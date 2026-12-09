#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <opencv2/opencv.hpp>

#define FILTER_RADIUS 2

void swapQuadrants(cv::Mat &complexImage){
    cv::Mat A, B, C, D;
    cv::Mat tmp;

    int center_x = complexImage.cols/2;
    int center_y = complexImage.rows/2;

    A = complexImage(cv::Rect(0, 0, center_x, center_y));
    B = complexImage(cv::Rect(center_x, 0, center_x, center_y));
    C = complexImage(cv::Rect(0, center_y, center_x, center_y));
    D = complexImage(cv::Rect(center_x, center_y, center_x, center_y));

    A.copyTo(tmp);
    D.copyTo(A);
    tmp.copyTo(D);

    B.copyTo(tmp);
    C.copyTo(B);
    tmp.copyTo(C);
}

void makeFilter(const cv::Mat &image, cv::Mat &filter){
    cv::Mat_<float> filter2D(image.rows, image.cols);

    int center_x = image.rows/2;
    int center_y = image.cols/2;
    
    double higher_gain = 1.0;
    double lower_gain = 0.25;
    double D0, D;
    D0 = (double)pow(FILTER_RADIUS, 2);
    for(int i = 0; i < image.rows; i++){
        for(int j = 0; j < image.cols; j++){
            D = (double)(pow(center_x - i, 2) + pow(center_y - j, 2));
            filter2D.at<float>(i, j) = (higher_gain - lower_gain)*(1.0 - exp(-((D*D)/(D0*D0)))) + lower_gain;
        }
    }

    cv::Mat planes[] = {cv::Mat_<float>(filter2D), cv::Mat::zeros(filter2D.size(), CV_32F)};
    cv::merge(planes, 2, filter);
}

int main(int argc, char* argv[]) {
    cv::Mat image, padded, complexImage;
    cv::Mat filter;
    std::vector<cv::Mat> planos;

    if(argc != 2){
        std::cerr << "Uso esperado: " << argv[0] << " <filename>";
        return -1;
    }
    image = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    if(image.empty()){
        std::cerr << "Erro ao tentar abrir a imagem " << argv[1];
        return -1;
    }
    cv::imshow("image", image);

    int dft_M = cv::getOptimalDFTSize(image.rows);
    int dft_N = cv::getOptimalDFTSize(image.cols);
    image.convertTo(image, CV_32F);
    cv::add(image, cv::Scalar::all(1), image);
    cv::log(image, image);
    cv::copyMakeBorder(
        image, padded, 
        0, dft_M - image.rows, 
        0, dft_N - image.cols,
        cv::BORDER_CONSTANT, cv::Scalar(0,0,0)
    );

    planos.push_back(cv::Mat_<float>(padded));
    planos.push_back(cv::Mat::zeros(padded.size(), CV_32F));
    cv::merge(planos, complexImage);

    cv::dft(complexImage, complexImage);
    swapQuadrants(complexImage);
    makeFilter(complexImage, filter);
    cv::mulSpectrums(complexImage, filter, complexImage, 0);

    swapQuadrants(complexImage);
    cv::idft(complexImage, complexImage, cv::DFT_SCALE);
    cv::split(complexImage, planos);

    cv::Rect roi(0, 0, image.cols, image.rows);
    cv::exp(planos[0], planos[0]);
    cv::subtract(planos[0], cv::Scalar::all(1), planos[0]);
    cv::Mat result = planos[0](roi);

    cv::normalize(result, result, 0, 1, cv::NORM_MINMAX);

    cv::imshow("filtered", result);
    cv::imwrite("../dft-filter.png", result * 255);
    for(;;){
        if(cv::waitKey() == 27) break;
    }
    return 0;
}