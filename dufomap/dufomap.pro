QT += core
QT -= gui

TEMPLATE = lib
TARGET = dufomap
DEFINES += dufomap_LIBRARY

QMAKE_CXXFLAGS += -std=c++20
QMAKE_CXXFLAGS += -O3
QMAKE_CXXFLAGS += -fopenmp
QMAKE_LFLAGS   += -fopenmp
DEFINES += UFO_PARALLEL
LIBS += -ltbb
LIBS += -fopenmp

INCLUDEPATH += /usr/include/eigen3
QT_CONFIG -= no-pkg-config
CONFIG += link_pkgconfig
PKGCONFIG += eigen3

HEADERS += \
    algorithm/algorithm.hpp \
    container/range.hpp \
    container/range_map.hpp \
    container/range_set.hpp \
    container/small_vector.hpp \
    geometry/aabb.hpp \
    geometry/aabc.hpp \
    geometry/bounding_volume.hpp \
    geometry/capsule.hpp \
    geometry/closest_point.hpp \
    geometry/cone.hpp \
    geometry/contains.hpp \
    geometry/cylinder.hpp \
    geometry/ellipsoid.hpp \
    geometry/frustum.hpp \
    geometry/geometry.hpp \
    geometry/helper.hpp \
    geometry/intersects.hpp \
    geometry/line.hpp \
    geometry/line_segment.hpp \
    geometry/minimum_distance.hpp \
    geometry/obb.hpp \
    geometry/plane.hpp \
    geometry/point.hpp \
    geometry/ray.hpp \
    geometry/rectangle.hpp \
    geometry/sphere.hpp \
    geometry/triangle.hpp \
    indicators.hpp \
    map/bit_set.hpp \
    map/buffer.hpp \
    map/code.hpp \
    map/code_or_index.hpp \
    map/color/color.hpp \
    map/color/color_map.hpp \
    map/color/color_predicate.hpp \
    map/count/count_map.hpp \
    map/count/count_predicate.hpp \
    map/distance/distance_map.hpp \
    map/distance/distance_node.hpp \
    map/distance/distance_predicate.hpp \
    map/empty/empty_map.hpp \
    map/empty/empty_predicate.hpp \
    map/free/free_map.hpp \
    map/free/free_predicate.hpp \
    map/index.hpp \
    map/integration/grid.hpp \
    map/integration/integration.hpp \
    map/integration/integration_impl.hpp \
    map/integration/integration_parameters.hpp \
    map/integration/integration_point.hpp \
    map/integration/integration_point_cloud.hpp \
    map/integration/misses.hpp \
    map/integration/misses/1.hpp \
    map/integration/misses/2.hpp \
    map/intensity/intensity_map.hpp \
    map/intensity/intensity_predicate.hpp \
    map/io.hpp \
    map/key.hpp \
    map/label/label_map.hpp \
    map/label/label_predicate.hpp \
    map/labels/label_set.hpp \
    map/labels/labels_map.hpp \
    map/labels/labels_predicate.hpp \
    map/node.hpp \
    map/occupancy/occupancy_map.hpp \
    map/occupancy/occupancy_predicate.hpp \
    map/octree/octree.hpp \
    map/octree/octree_iterator.hpp \
    map/octree/octree_map.hpp \
    map/octree/octree_predicate.hpp \
    map/point.hpp \
    map/point/point_map.hpp \
    map/point/point_predicate.hpp \
    map/point_cloud.hpp \
    map/points/points_map.hpp \
    map/points/points_predicate.hpp \
    map/points_color/points_color_map.hpp \
    map/points_color/points_color_predicate.hpp \
    map/predicate/predicate.hpp \
    map/predicate/satisfies.hpp \
    map/predicate/spatial.hpp \
    map/ray_caster/ray_caster.hpp \
    map/reflection/reflection.hpp \
    map/reflection/reflection_map.hpp \
    map/reflection/reflection_predicate.hpp \
    map/seen_free/seen_free_map.hpp \
    map/seen_free/seen_free_predicate.hpp \
    map/semantic/semantic.hpp \
    map/semantic/semantic_map.hpp \
    map/semantic/semantic_predicate.hpp \
    map/semantics/semantic.hpp \
    map/semantics/semantic_map.hpp \
    map/semantics/semantic_mapping.hpp \
    map/semantics/semantic_node.hpp \
    map/semantics/semantic_predicate.hpp \
    map/semantics/semantic_propagation.hpp \
    map/semantics/semantics.hpp \
    map/semantics/semantics_reference.hpp \
    map/surfel/surfel.hpp \
    map/surfel/surfel_map.hpp \
    map/surfel/surfel_predicate.hpp \
    map/surfel/surfel_util.hpp \
    map/time/time_map.hpp \
    map/time/time_predicate.hpp \
    map/types.hpp \
    map/ufomap.hpp \
    map/value/value_map.hpp \
    map/value/value_predicate.hpp \
    math/logit.hpp \
    math/pose6.hpp \
    math/quaternion.hpp \
    math/util.hpp \
    math/vector3.hpp \
    toml.hpp \
    util/enum.hpp \
    util/iterator_wrapper.hpp \
    util/timing.hpp \
    util/type_traits.hpp

SOURCES += \
    dufomap.cpp \
    map/io.cpp

unix { target.path = /usr/lib }
!isEmpty(target.path): INSTALLS += target

INCLUDEPATH += /usr/include/pcl-1.10
DEPENDPATH  += /usr/include/pcl-1.10
LIBS += -lpcl_common -lpcl_filters -lpcl_io -lpcl_kdtree \
        -lpcl_sample_consensus -lpcl_search -lpcl_segmentation -lpcl_visualization

INCLUDEPATH += /usr/include/liblzf
DEPENDPATH  += /usr/include/liblzf

LIBS += -llzf
