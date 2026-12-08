#ifndef DUFOMAPNODE_H
#define DUFOMAPNODE_H

#include <QObject>
#include <cstdint>
#include <memory>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Geometry>

// DUFOMap
#include <map/ufomap.hpp>
#include <map/types.hpp>
#include <map/point_cloud.hpp>
#include <math/pose6.hpp>
#include <geometry/point.hpp>
#include <map/integration/integration_parameters.hpp>

class DufomapNode : public QObject {
    Q_OBJECT
public:
    explicit DufomapNode(QObject* parent = nullptr);
    ~DufomapNode() override;

public slots:
    void onPointCloud(const float* body_pcl, uint32_t size_pcl,
                      const float* T_arr_16, double scan_stamp);
    void WindowState(uint8_t state);

signals:
    void staticPointsReady(const float* pcl_data, uint32_t size, const float* T_arr_16);
    void dynamicPointsReady(const float* pcl_data, uint32_t size, const float* T_arr_16);

private:
    // DUFOMap
    using MapType = ufo::Map<ufo::MapType::SEEN_FREE | ufo::MapType::REFLECTION | ufo::MapType::LABEL>;
    std::unique_ptr<MapType> map_;
    ufo::IntegrationParams params_;

    // Параметры
    float resolution_ = 0.1f;   // voxel size
    float d_s_ = 0.2f;          // inflate_hits_dist (sensor noise)
    int   d_p_ = 1;             // inflate_unknown_compensation (localization error)
    int   propagate_every_n_ = 1;  // вызывать oncePropagateCluster каждые N кадров
    int   frame_counter_ = 0;

    // Буферы для сигналов (как в MDetectorNode)
    float* stead_data_ = nullptr;
    bool   stead_guard_ = false;
    uint32_t stead_size_ = 0;

    float* dyn_data_ = nullptr;
    bool   dyn_guard_ = false;
    uint32_t dyn_size_ = 0;

    float T_arr_saved_[16] = {0};
    uint8_t state_windosw = 0;

    // Вспомогательные
    void convertBodyToWorld(const float* body_pcl, uint32_t size_pcl,
                            const float* T_arr_16,
                            ufo::PointCloud& cloud,
                            ufo::Pose6f& pose);
};

#endif // DUFOMAPNODE_H
