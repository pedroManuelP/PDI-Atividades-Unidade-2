#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>
#include <random>

#define STEP 5
#define JITTER 3
#define RAIO 3          // raio dos pontos do pontilhismo básico
#define RAIO_BORDA 2    // raio dos pontos desenhados sobre as bordas

int top_slider = 10;
int top_slider_max = 200;

cv::Mat image, border, points;

// ---------------------------------------------------------------
// 1) Gera a imagem pontilhista básica (fundo branco + pontos)
// ---------------------------------------------------------------
cv::Mat pontilhismo_basico() {
  std::vector<int> xrange, yrange;
  int width  = image.cols;
  int height = image.rows;

  xrange.resize(height / STEP);
  yrange.resize(width  / STEP);
  std::iota(xrange.begin(), xrange.end(), 0);
  std::iota(yrange.begin(), yrange.end(), 0);

  for (size_t i = 0; i < xrange.size(); i++)
    xrange[i] = xrange[i] * STEP + STEP / 2;
  for (size_t i = 0; i < yrange.size(); i++)
    yrange[i] = yrange[i] * STEP + STEP / 2;

  cv::Mat out(height, width, CV_8U, cv::Scalar(255));

  unsigned seed = std::chrono::system_clock::now()
                      .time_since_epoch().count();

  std::shuffle(xrange.begin(), xrange.end(),
               std::default_random_engine(seed));

  for (auto i : xrange) {
    std::shuffle(yrange.begin(), yrange.end(),
                 std::default_random_engine(seed));
    for (auto j : yrange) {
      int x = i + std::rand() % (2 * JITTER) - JITTER + 1;
      int y = j + std::rand() % (2 * JITTER) - JITTER + 1;

      // clamping para não sair da imagem
      x = std::clamp(x, 0, height - 1);
      y = std::clamp(y, 0, width  - 1);

      int gray = image.at<uchar>(x, y);
      cv::circle(out, cv::Point(y, x), RAIO,
                 cv::Scalar(gray, gray, gray),
                 cv::FILLED, cv::LINE_AA);
    }
  }
  return out;
}

// ---------------------------------------------------------------
// 2) Desenha pontos nas posições dos pixels de borda (Canny)
//    -> preserva a informação de contorno no resultado final
// ---------------------------------------------------------------
void desenhar_bordas(cv::Mat &out) {
  for (int r = 0; r < border.rows; r++) {
    for (int c = 0; c < border.cols; c++) {
      if (border.at<uchar>(r, c) == 255) {
        // mantém o tom de cinza original naquele pixel
        int gray = image.at<uchar>(r, c);
        cv::circle(out, cv::Point(c, r), RAIO_BORDA,
                   cv::Scalar(gray, gray, gray),
                   cv::FILLED, cv::LINE_AA);
      }
    }
  }
}

// ---------------------------------------------------------------
// 3) Callback do trackbar: atualiza Canny + resultado final
// ---------------------------------------------------------------
void atualizar(int, void*) {
  cv::Canny(image, border, top_slider, 3 * top_slider);
  cv::imshow("Canny", border);

  points = pontilhismo_basico();
  desenhar_bordas(points);
  cv::imshow("Canny + Pontilhismo", points);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cout << "Uso: " << argv[0] << " imagem.jpg\n";
    return -1;
  }

  image = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
  if (image.empty()) {
    std::cout << "Não foi possível abrir a imagem.\n";
    return -1;
  }

  std::srand(std::time(0));

  cv::namedWindow("Canny + Pontilhismo", cv::WINDOW_AUTOSIZE);
  cv::namedWindow("Canny",               cv::WINDOW_AUTOSIZE);

  cv::createTrackbar("Threshold inferior",
                     "Canny + Pontilhismo",
                     &top_slider, top_slider_max,
                     atualizar);

  atualizar(top_slider, 0);
  
  for(;;){
    if(cv::waitKey() == 27)break;
  }
  cv::imwrite("cannypoints.jpg", points);
  return 0;
}