#include <iostream>
#include <opencv2/opencv.hpp>

int main(int argc, char** argv) {
  cv::Mat image, image32f, imageFiltered, image1, image2, image3;

  image = imread(argv[1], cv::IMREAD_GRAYSCALE);

  if (!image.data) {
    std::cout << "imagem nao carregou corretamente\n";
    return (-1);
  }

  float gauss[] = {0.0625, 0.125,  0.0625, 0.125, 0.25,
                   0.125,  0.0625, 0.125,  0.0625};
  cv::Mat mask(3, 3, CV_32F, gauss);
  image.convertTo(image32f, CV_32F);
  cv::filter2D(image32f, imageFiltered, image32f.depth(), mask, cv::Point(1, 1), cv::BORDER_REPLICATE);
  imageFiltered.convertTo(image1, CV_8U);

  cv::addWeighted(image32f, 1.0, imageFiltered, 1.0, 0.0, image2);
  image2.convertTo(image2, CV_8U);
  cv::threshold(image2, image3, 1, 255, cv::THRESH_BINARY + cv::THRESH_OTSU);

  cv::imshow("original", image);
  cv::imshow("gauss filtered", image1);
  cv::imshow("alpha*original + beta*gauss", image2);
  cv::imshow("otsu", image3);
  cv::imwrite("../otsu.png", image3);

  cv::waitKey();
  return 0;
}