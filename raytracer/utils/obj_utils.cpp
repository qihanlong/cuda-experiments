#include <fstream>
#include <iostream>
#include <sstream>

#include "obj_utils.h"

using namespace std;

namespace obj_utils
{

ObjContent::ObjContent(const string& filename) {
    last_load_success = LoadFromFile(filename);
}

bool ObjContent::LoadFromFile(const string& filename) {
    string text;
    
    ifstream readFile(filename);
    
    if (!readFile.is_open()) {
        cout << "Failed to open " << filename << std::endl;
        return false;
    }
    
    while (std::getline(readFile, text)) {
        cout << text << endl;
    }
    readFile.close();
    return false;
}

}  // namespace obj_utils