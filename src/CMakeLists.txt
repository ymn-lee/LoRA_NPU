CMAKE_MINIMUM_REQUIRED(VERSION 3.15)

# project setting
set(LIB_NAME "Simulator")

# set source and headers
file(GLOB_RECURSE SRC_FILES
  "${CMAKE_SOURCE_DIR}/src/*.h"
  "${CMAKE_SOURCE_DIR}/src/*.cc"
)

# build
add_executable(${LIB_NAME} ${SRC_FILES})
add_library(${LIB_NAME}_lib ${SRC_FILES})


if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_options(${LIB_NAME}       PRIVATE -O0 -g -fsanitize=address)
    target_compile_options(${LIB_NAME}_lib   PRIVATE -O0 -g -fsanitize=address)
    target_link_options(${LIB_NAME}         PRIVATE -fsanitize=address)
    target_link_options(${LIB_NAME}_lib     PRIVATE -fsanitize=address)
else()
    target_compile_options(${LIB_NAME}       PRIVATE -O3 -DNDEBUG)
    target_compile_options(${LIB_NAME}_lib   PRIVATE -O3 -DNDEBUG)
endif()

