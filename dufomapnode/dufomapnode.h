#ifndef DUFOMAPNODE_H
#define DUFOMAPNODE_H

#include <QObject>
#include <cstdint>
#include <memory>
#include <Eigen/Core>
#include <Eigen/Geometry>

// Forward declaration
class DufomapImpl;  // скрытая реализация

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
    std::unique_ptr<DufomapImpl> impl_;  // PIMPL
    uint8_t state_windosw = 0;
};

#endif
