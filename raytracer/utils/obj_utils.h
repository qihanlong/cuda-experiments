#ifndef OBJ_UTILS_H
#define OBJ_UTILS_H

namespace obj_utils
{

class ObjContent {
  private:
    bool last_load_success;

  public:
    ObjContent();
    ObjContent(const std::string& filename);
  
    bool LoadFromFile(const std::string& filename);
};

}  // namespace obj_utils

#endif