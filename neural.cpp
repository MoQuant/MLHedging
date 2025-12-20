#include <iostream>
#include <torch/torch.h>
#include <vector>
#include <map>
#include <string>
#include <curl/curl.h>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <algorithm>
#include <sstream>

using namespace boost::property_tree;

std::string key(){
    return "";
}

std::string address(std::string ticker){
    return "https://financialmodelingprep.com/stable/historical-price-eod/light?symbol=" + ticker + "&apikey=" + key();
}

size_t WriteCallback(void* contents, size_t size, size_t nmemb, std::string* data) {
    size_t totalSize = size * nmemb;
    data->append((char*)contents, totalSize);
    return totalSize;
}

std::string Request(const std::string& url) {
    CURL* curl;
    CURLcode res;
    std::string response;

    curl = curl_easy_init(); 
    if(curl) {
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response); 

        res = curl_easy_perform(curl);
        curl_easy_cleanup(curl);
    }
    return response;
}

void Cyclone(std::map<std::string, double> & F, std::string ticker){

    auto drift = [](std::vector<double> u){
        double total = 0;
        for(auto & i : u){
            total += i;
        }
        total /= (double) u.size();
        return total;
    };

    auto sigma = [&](std::vector<double> u){
        double total = 0;
        double mu = drift(u);
        for(auto & i : u){
            total += pow(i - mu, 2);
        }
        total /= ((double) u.size() - 1);
        return pow(total, 0.5);
    };


    std::string response = Request(address(ticker));
    std::stringstream ss(response);
    ptree df;
    read_json(ss, df);
    std::vector<double> prices, returns;

    for(ptree::const_iterator it = df.begin(); it != df.end(); ++it){
        for(ptree::const_iterator jt = it->second.begin(); jt != it->second.end(); ++jt){
            if(jt->first == "price"){
                prices.push_back(jt->second.get_value<double>());
            }
        }
    }
    std::reverse(prices.begin(), prices.end());
    for(int i = 1; i < prices.size(); ++i){
        returns.push_back(prices[i]/prices[i-1] - 1.0);
    }
    F["S"] = prices[prices.size() - 1];
    F["drift"] = drift(returns);
    F["sigma"] = sigma(returns);
}

struct NNET : torch::nn::Module {

    torch::nn::Linear layer1{nullptr}, layer2{nullptr};

    NNET(){
        layer1 = register_module("layer1", torch::nn::Linear(2, 16));
        layer2 = register_module("layer2", torch::nn::Linear(16, 1));
    }

    torch::Tensor forward(torch::Tensor x){
        x = torch::relu(layer1->forward(x));
        x = layer2->forward(x);
        return x;
    }

};

int main()
{
    std::string ticker = "SPY";
    std::map<std::string, double> F;
    Cyclone(std::ref(F), ticker);

    NNET model;

    int epochs = 100;
    int N = 200;
    double T = 1.0;

    double strike = F["S"]*1.11;

    torch::Tensor ST = F["S"]*torch::exp((F["drift"] - 0.5*pow(F["sigma"], 2))*T + F["sigma"]*torch::randn(N));
    torch::Tensor tau = torch::rand(N)*T;

    torch::Tensor X = torch::stack({ST, tau}).transpose(-2, 1);

    torch::Tensor Y = ST - strike;

    torch::Tensor hedge_ratio = torch::tensor({1.0}, torch::requires_grad(true));

    std::vector<torch::Tensor> params;
    for(auto & i : model.parameters()){
        params.push_back(i);
    }
    params.push_back(hedge_ratio);

    torch::optim::Adam optimizer(params, torch::optim::AdamOptions(0.001));
    torch::nn::MSELoss criterion;

    for(int epoch = 0; epoch < epochs; ++epoch){
        torch::Tensor the_out = model.forward(X);
        torch::Tensor loss = params[params.size() - 1]*criterion(the_out, Y.view({-1, 1}));
        optimizer.zero_grad();
        loss.backward();
        optimizer.step();
        std::cout << "Epoch: " << epoch + 1 << " | Loss: " << loss.item() << std::endl;
    }

    std::cout << "\nStock Examined: " << ticker << std::endl;
    std::cout << "Delta Hedging Ratio: " << params[params.size() - 1] << std::endl;

    return 0;
}