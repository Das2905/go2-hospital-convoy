cmake_minimum_required(VERSION 3.16)
project(tag_preprocess LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

if(APPLE)
  # RoboStack (pixi) exports the Python message bindings as link dependencies of rclcpp; macOS cannot load them
  # outside Python (symbol not found: _PyExc_RuntimeError). Drop unused dylibs, as conda's own builds do.
  add_link_options(LINKER:-dead_strip_dylibs)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(apriltag REQUIRED)

# ROS-free core: preprocessing, tag selection and the AprilTag wrapper (unit-tested without a ROS graph)
add_library(tag_preprocess_core STATIC src/preprocess.cpp src/apriltag_detector.cpp)
set_target_properties(tag_preprocess_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tag_preprocess_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${OpenCV_INCLUDE_DIRS})
target_link_libraries(tag_preprocess_core PUBLIC ${OpenCV_LIBS} apriltag::apriltag)

add_executable(tag_preprocess_node src/tag_preprocess_node.cpp)
target_link_libraries(tag_preprocess_node
  tag_preprocess_core rclcpp::rclcpp ${sensor_msgs_TARGETS} ${vision_msgs_TARGETS})
install(TARGETS tag_preprocess_node DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_preprocess test/test_preprocess.cpp)
  target_link_libraries(test_preprocess tag_preprocess_core)

  ament_add_gtest(test_apriltag_detector test/test_apriltag_detector.cpp)
  target_link_libraries(test_apriltag_detector tag_preprocess_core)

  ament_add_gtest(test_parity test/test_parity.cpp)
  target_link_libraries(test_parity tag_preprocess_core)
  target_compile_definitions(test_parity PRIVATE
    PARITY_VECTORS="${CMAKE_CURRENT_SOURCE_DIR}/test/parity_vectors.csv")
endif()

ament_package()
