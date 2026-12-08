template<typename T>
class vec3d {
public:
  T x,y,z;
  vec3d() : x(T(0)), y(T(0)), z(T(0)) {}
  vec3d(const T _x, const T _y, const T _z) : x(_x), y(_y), z(_z) {}
  vec3d(const T s) : x(s), y(s), z(s) {}
  vec3d(const vec3d & v) : x(v.x), y(v.y), z(v.z) {}

  vec3d operator  + (const vec3d & rhs) const {
    return vec3d(x+rhs.x, y+rhs.y, z+rhs.z);
  }

  const vec3d & operator += (const vec3d rhs) {
    (*this) = (*this) + rhs;
    return (*this);
  }

  vec3d operator - (const vec3d & rhs) const{
    return vec3d(x - rhs.x, y - rhs.y, z - rhs.z);
  }

  const vec3d & operator -= (const vec3d & rhs){
    (*this) = (*this) - rhs;
    return (*this);
  }

  vec3d operator * (const T s) const{
    return vec3d(x * s, y * s, z * s);
  }

  const vec3d & operator *= (const T s){
    (*this) = (*this) * s;
    return (*this);
  }

  friend vec3d operator * (const T s, const vec3d & v){
    return (v * s);
  }

  vec3d operator / (const T s) const{
    return vec3d(x / s, y / s, z / s);
  }

  const vec3d & operator /= (const T s){
    (*this) = (*this) / s;
    return (*this);
  }

  const vec3d & operator + () const {
    return (* this);
  }

  const vec3d operator - () const {
    return vec3d(-x, -y, -z);
  }

  T operator * (const vec3d & rhs) const{
    return (x * rhs.x) + (y * rhs.y) + (z * rhs.z);
  }

  vec3d operator ^ (const vec3d & rhs) const{
    return vec3d( (y * rhs.z - z * rhs.y),
		  (z * rhs.x - x * rhs.z),
		  (x * rhs.y - y * rhs.x) );
  }

  T getNorm() const {
    return (std::sqrt(x*x + y*y + z*z));
  }

  T getNorm2() const {
    return (x*x + y*y + z*z);
  }
};
