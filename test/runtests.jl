using GWBackground
using Test
using TestItemRunner

# Test group, from `Pkg.test(; test_args = ["core"])`. CI runs `core` and `turing` in parallel.
const TEST_GROUP = isempty(ARGS) ? "all" : only(ARGS)
TEST_GROUP in ("all", "core", "turing") ||
    throw(ArgumentError("unknown test group $TEST_GROUP"))

function selected_test(item)
    TEST_GROUP == "all" && return true
    return (:turing in item.tags) == (TEST_GROUP == "turing")
end

# The test items share this process, so this must come before any of them loads DynamicPPL.
@test Base.get_extension(GWBackground, :GWBackgroundDynamicPPLExt) === nothing

@run_package_tests filter = selected_test
