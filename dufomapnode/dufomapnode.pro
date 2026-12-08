QT += core
QT -= gui

TEMPLATE = lib
TARGET = dufomapnode
CONFIG += c++20

QMAKE_CXXFLAGS += -O3
QMAKE_CXXFLAGS += -fopenmp
QMAKE_CXXFLAGS += -std=c++20
QMAKE_LFLAGS += -fopenmp
DEFINES += UFO_PARALLEL
LIBS += -ltbb
LIBS += -fopenmp

INCLUDEPATH += /usr/include/eigen3
INCLUDEPATH += /usr/include/pcl-1.10
INCLUDEPATH += /usr/include/liblzf

HEADERS += dufomapnode.h
SOURCES += dufomapnode.cpp

# Линковка с DUFOMap
unix:!macx: LIBS += -L$$OUT_PWD/../dufomap/ -ldufomap

INCLUDEPATH += $$PWD/../dufomap
DEPENDPATH += $$PWD/../dufomap

unix { target.path = /usr/lib }
!isEmpty(target.path): INSTALLS += target


