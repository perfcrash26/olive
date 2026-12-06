// M2 smoke test: kernel DbgPrint, integer/x87/SSE math and the nxdk C runtime, then return to the dashboard.
#include <stdio.h>
#include <string.h>
#include <xboxkrnl/xboxkrnl.h>

static volatile int six = 6, seven = 7;
static volatile float f15 = 1.5f;

int main(void)
{
    DbgPrint("dbgtest: hello from the Xbox side\n");
    DbgPrint("dbgtest: 6*7=%d\n", six * seven);
    double d = f15 * 3.25;
    DbgPrint("dbgtest: float*1000=%d\n", (int)(d * 1000));
    char buf[64];
    snprintf(buf, sizeof buf, "snprintf %d %s %.3f", 42, "ok", d);
    DbgPrint("dbgtest: %s\n", buf);
    unsigned sum = 0;
    for (unsigned i = 0; i < 1000; i++) sum += i * i;
    DbgPrint("dbgtest: sum=%u\n", sum);
    DbgPrint("dbgtest: DONE\n");
    HalReturnToFirmware(HalQuickRebootRoutine);
    return 0;
}
