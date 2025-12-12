#include <iostream>
#include <torch/torch.h>
#include <vector>
#include <map>
#include <string>
#include <curl/curl.h>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>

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

std::map<std::string, double> StockData(std::string ticker){
    auto drift = [](std::vector<double> x){
        double total = 0;
        for(auto & i : x){
            total += i;
        }
        return total / (double) x.size();
    };

    auto stdev = [&](std::vector<double> x){
        double total = 0;
        double mu = drift(x);
        for(auto & i : x){
            total += pow(i - mu, 2);
        }
        return pow(total / ((double) x.size() - 1), 0.5);
    };

    std::map<std::string, double> result;
    std::string response = Request(address(ticker));
    std::stringstream ss(response);
    ptree df;
    read_json(ss, df);
    std::vector<double> prices, ror;

    for(ptree::const_iterator it = df.begin(); it != df.end(); ++it){
        for(ptree::const_iterator jt = it->second.begin(); jt != it->second.end(); ++jt){
            if(jt->first == "price"){
                prices.push_back(jt->second.get_value<double>());
            }
        }
    }

    std::reverse(prices.begin(), prices.end());

    for(int i = 1; i < prices.size(); ++i){
        ror.push_back(prices[i]/prices[i-1] - 1.0);
    }

    result["S"] = prices[prices.size() - 1];
    result["drift"] = drift(ror);
    result["sigma"] = stdev(ror);

    return result;
}

struct HedgingRatio : torch::nn::Module {
    torch::nn::Linear layer1{nullptr}, layer2{nullptr}, layer3{nullptr};

    HedgingRatio(int64_t var_size){
        layer1 = register_module("layer1", torch::nn::Linear(var_size, 16));
        layer2 = register_module("layer2", torch::nn::Linear(16, 16));
        layer3 = register_module("layer3", torch::nn::Linear(16, var_size));
    }

    torch::Tensor forward(torch::Tensor x){
        x = torch::relu(layer1->forward(x));
        x = torch::relu(layer2->forward(x));
        x = layer3->forward(x);
        return x;
    }

};

int main()
{
    std::string ticker = "SPY";

    std::map<std::string, double> params = StockData(ticker);

    int steps = 100;
    double t = 1.0 / 252.0;
    double K = 700.00;
    int epochs = 300;

    torch::Tensor ST = params["S"]*torch::exp((params["drift"] - 0.5*pow(params["sigma"], 2))*t - params["sigma"]*torch::randn(steps));
    torch::Tensor S0 = torch::full_like(ST, params["S"]);

    torch::Tensor Y = K - ST;
    
    HedgingRatio model(1);
    
    torch::Tensor hedge = torch::tensor({1.0}, torch::requires_grad(true));

    std::vector<torch::Tensor> items;
    for(auto & i : model.parameters()){
        items.push_back(i);
    }
    items.push_back(hedge);

    torch::optim::Adam optimizer(items, torch::optim::AdamOptions(0.005));
    
    for(int epoch = 1; epoch < epochs; ++epoch){
        torch::Tensor the_output = model.forward(S0.view({-1, 1}));
        torch::Tensor pnl = items[items.size()-1]*(ST - S0);
        torch::Tensor loss = torch::mean(pow(Y - pnl, 2));
        optimizer.zero_grad();
        loss.backward();
        optimizer.step();
        std::cout << "Epoch: " << epoch << " | Loss: " << loss.item() << std::endl;
    }



    std::cout << "\nStock: " << ticker << std::endl;
    std::cout << "Hedging Ratio: " << items[items.size()-1] << std::endl;
    

    return 0;
}
