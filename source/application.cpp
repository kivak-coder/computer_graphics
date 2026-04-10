#define GLM_FORCE_DEPTH_ZERO_TO_ONE 
#include "application.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstring>

namespace application {

struct Vertex {
    glm::vec3 pos;
    glm::vec3 color;
};

struct UniformBufferObject {
    alignas(16) glm::mat4 model;
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
    alignas(16) glm::vec3 color;
};

std::vector<Vertex> vertices;
std::vector<uint32_t> indices;
uint32_t index_count = 0;
double last_frame_time = 0.0;

VkPipeline pipeline = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_alloc;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_alloc;
VkBuffer ubo_buffer = VK_NULL_HANDLE;
VmaAllocation ubo_alloc;
void* ubo_mapped = nullptr;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

float color[3] = { 1.0f, 0.5f, 0.2f };
float position[3] = { 0.0f, 0.0f, 0.0f };
float rotation[3] = { 0.0f, 0.0f, 0.0f };
float scale[3] = { 1.0f, 1.0f, 1.0f };
int projection_mode = 0; 
bool is_paused = false;
float anim_speed = 1.0f;
float anim_radius = 2.0f;
double anim_time = 0.0;


std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << "\n";
        return {};
    }
    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule shaderModule;
    if (vkCreateShaderModule(graphics::internal::context.device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        std::cerr << "Failed to create shader module\n";
    }
    return shaderModule;
}

void generateCylinder() {
    int segments = 50;
    float radius = 1.0f;
    float height = 2.0f;
    float halfH = height / 2.0f;

    for (int i = 0; i <= segments; ++i) {
        float angle = (float)i / segments * 2.0f * 3.14159265f;
        float x = cos(angle) * radius;
        float z = sin(angle) * radius;
        
        glm::vec3 cTop((x/radius)*0.5f+0.5f, (halfH/height)*0.5f+0.5f, (z/radius)*0.5f+0.5f);
        glm::vec3 cBot((x/radius)*0.5f+0.5f, 0.0f, (z/radius)*0.5f+0.5f);
    
        vertices.push_back({ glm::vec3(x, halfH, z), cTop }); 
        vertices.push_back({ glm::vec3(x, -halfH, z), cBot }); 
    }
    for (int i = 0; i < segments; ++i) {
        uint32_t top1 = i * 2, bot1 = i * 2 + 1, top2 = (i + 1) * 2, bot2 = (i + 1) * 2 + 1;
        indices.insert(indices.end(), { top1, top2, bot1, top2, bot2, bot1 });
    }
    uint32_t topC = vertices.size(); vertices.push_back({ glm::vec3(0, halfH, 0), glm::vec3(1,1,1) });
    uint32_t botC = vertices.size(); vertices.push_back({ glm::vec3(0, -halfH, 0), glm::vec3(0.5f,0.5f,0.5f) });
    for (int i = 0; i < segments; ++i) {
        uint32_t top1 = i*2, top2 = (i+1)*2;
        indices.insert(indices.end(), { topC, top2, top1 });
        uint32_t bot1 = i*2+1, bot2 = (i+1)*2+1;
        indices.insert(indices.end(), { botC, bot1, bot2 });
    }
    index_count = static_cast<uint32_t>(indices.size());
}

bool initialize() {
    generateCylinder();
    auto& ctx = graphics::internal::context;

    VkDeviceSize vSize = sizeof(Vertex) * vertices.size();
    VkBufferCreateInfo bufInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bufInfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bufInfo.size = vSize;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo mapInfo;

    if (vmaCreateBuffer(ctx.allocator, &bufInfo, &allocInfo,
                        &vertex_buffer, &vertex_alloc,
                        &mapInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create vertex buffer\n";
        return false;
    }    
    memcpy(mapInfo.pMappedData, vertices.data(), (size_t)vSize);

    VkDeviceSize iSize = sizeof(uint32_t) * indices.size();
    bufInfo.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    bufInfo.size = iSize;
    if (vmaCreateBuffer(ctx.allocator, &bufInfo, &allocInfo, &index_buffer, &index_alloc, &mapInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create index buffer\n";
        return false;

    }
    memcpy(mapInfo.pMappedData, indices.data(), (size_t)iSize);

    bufInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bufInfo.size = sizeof(UniformBufferObject);
    if (vmaCreateBuffer(ctx.allocator, &bufInfo, &allocInfo, &ubo_buffer, &ubo_alloc, &mapInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create uniform buffer\n";
        return false;

    }
    ubo_mapped = mapInfo.pMappedData;

    VkDescriptorSetLayoutBinding uboBinding{};
    uboBinding.binding = 0;
    uboBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    uboBinding.descriptorCount = 1;
    uboBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &uboBinding;
	if (vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr, &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Ошибка: Не удалось создать Descriptor Set Layout\n";
		return false;
	}
    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    poolInfo.maxSets = 1;
	if (vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Ошибка: Не удалось создать Descriptor Pool\n";
		return false;
	}
    VkDescriptorSetAllocateInfo allocSetInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocSetInfo.descriptorPool = descriptor_pool;
    allocSetInfo.descriptorSetCount = 1;
    allocSetInfo.pSetLayouts = &descriptor_set_layout;
    vkAllocateDescriptorSets(ctx.device, &allocSetInfo, &descriptor_set);

    VkDescriptorBufferInfo bufferDescInfo{ ubo_buffer, 0, sizeof(UniformBufferObject) };
    VkWriteDescriptorSet descWrite{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    descWrite.dstSet = descriptor_set;
    descWrite.dstBinding = 0;
    descWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descWrite.descriptorCount = 1;
    descWrite.pBufferInfo = &bufferDescInfo;
    vkUpdateDescriptorSets(ctx.device, 1, &descWrite, 0, nullptr);

    auto vertCode = readFile("shaders/shader.vert.spv");
    auto fragCode = readFile("shaders/shader.frag.spv");

    VkShaderModule vertMod = createShaderModule(vertCode);
    VkShaderModule fragMod = createShaderModule(fragCode);

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod;
    stages[0].pName = "main";
    stages[1] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragMod;
    stages[1].pName = "main";

    VkVertexInputBindingDescription bindDesc{ 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription attrDesc[2]{};
    attrDesc[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos) };
    attrDesc[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color) };

    VkPipelineVertexInputStateCreateInfo vertexInput{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &bindDesc;
    vertexInput.vertexAttributeDescriptionCount = 2;
    vertexInput.pVertexAttributeDescriptions = attrDesc;

    VkPipelineInputAssemblyStateCreateInfo assembly{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_BACK_BIT;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msaa{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState blendAttach{};
    blendAttach.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    blend.attachmentCount = 1;
    blend.pAttachments = &blendAttach;

    VkDynamicState dynStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynStates;

    VkPipelineLayoutCreateInfo layoutCI{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    layoutCI.setLayoutCount = 1;
    layoutCI.pSetLayouts = &descriptor_set_layout;
	if (vkCreatePipelineLayout(ctx.device, &layoutCI, nullptr, &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Ошибка: Не удалось создать Pipeline Layout\n";
		return false;
	}
    VkGraphicsPipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    pipeInfo.stageCount = 2;
    pipeInfo.pStages = stages;
    pipeInfo.pVertexInputState = &vertexInput;
    pipeInfo.pInputAssemblyState = &assembly;
    pipeInfo.pViewportState = &viewportState;
    pipeInfo.pRasterizationState = &raster;
    pipeInfo.pMultisampleState = &msaa;
    pipeInfo.pDepthStencilState = &depth;
    pipeInfo.pColorBlendState = &blend;
    pipeInfo.pDynamicState = &dynamic;
    pipeInfo.layout = pipeline_layout;
    pipeInfo.renderPass = ctx.render_pass; 

    VkResult result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipeline); 
    
    vkDestroyShaderModule(ctx.device, fragMod, nullptr);
    vkDestroyShaderModule(ctx.device, vertMod, nullptr);

    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline: "
                << result << "\n";
        return false;
    }
    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkQueueWaitIdle(ctx.graphics_queue); 
    
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, descriptor_set_layout, nullptr);
    vmaDestroyBuffer(ctx.allocator, ubo_buffer, ubo_alloc);
    vmaDestroyBuffer(ctx.allocator, index_buffer, index_alloc);
    vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_alloc);
}

void update(double time) {
    ImGui::Begin("Settings");
    ImGui::ColorEdit3("Color", color);
    ImGui::SliderFloat3("Position", position, -5.0f, 5.0f);
    ImGui::SliderFloat3("Rotate", rotation, 0.0f, 6.28f);
    ImGui::SliderFloat3("Scale", scale, 0.1f, 3.0f);
    ImGui::Combo("Projection", &projection_mode, "Perspective\0Orthographic\0");
    ImGui::Checkbox("Paused", &is_paused);
    ImGui::SliderFloat("Speed", &anim_speed, 0.1f, 5.0f);
    ImGui::SliderFloat("Radius", &anim_radius, 0.5f, 3.0f);
    ImGui::End();

    double delta_time = time - last_frame_time;
    last_frame_time = time;

    if (!is_paused) {
        anim_time += delta_time * anim_speed;
    }
    
    glm::mat4 model = glm::mat4(1.0f);
    float animX = cos(anim_time) * anim_radius;
    float animZ = sin(anim_time) * anim_radius;

    model = glm::translate(model, glm::vec3(position[0] + animX, position[1], position[2] + animZ));
    model = glm::rotate(model, (float)anim_time, glm::vec3(0.0f, 1.0f, 0.0f)); 
    model = glm::rotate(model, rotation[0], glm::vec3(1,0,0));
    model = glm::rotate(model, rotation[1], glm::vec3(0,1,0));
    model = glm::rotate(model, rotation[2], glm::vec3(0,0,1));
    model = glm::scale(model, glm::vec3(scale[0], scale[1], scale[2]));

    glm::vec3 camPos = glm::vec3(0.0f, 2.0f, 5.0f);
    glm::mat4 view = glm::lookAt(camPos, glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));

    auto& extent = graphics::internal::context.swapchain_extent;
    float aspect = (float)extent.width / (float)extent.height;
    glm::mat4 proj;
    if (projection_mode == 0) {
        proj = glm::perspective(glm::radians(45.0f), aspect, 0.1f, 100.0f);
    } else {
        float orthoSize = 5.0f;
        proj = glm::ortho(-orthoSize * aspect, orthoSize * aspect, -orthoSize, orthoSize, 0.1f, 100.0f);
    }
    proj[1][1] *= -1;

    UniformBufferObject ubo{};
    ubo.model = model;
    ubo.view = view;
    ubo.proj = proj;
    ubo.color = glm::vec3(color[0], color[1], color[2]);
    memcpy(ubo_mapped, &ubo, sizeof(ubo));
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;

    vkResetCommandBuffer(fd.command_buffer, 0);
    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(fd.command_buffer, &beginInfo);

    VkRenderPassBeginInfo rpInfo{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    rpInfo.renderPass = ctx.render_pass;
    rpInfo.framebuffer = fd.framebuffer;
    rpInfo.renderArea.extent = ctx.swapchain_extent;

    VkClearValue clearValues[2];
    clearValues[0].color = { {0.1f, 0.1f, 0.1f, 1.0f} }; 
    clearValues[1].depthStencil = { 1.0f, 0 };
    rpInfo.clearValueCount = 2;
    rpInfo.pClearValues = clearValues;

    vkCmdBeginRenderPass(fd.command_buffer, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    VkViewport viewport{ 0.0f, 0.0f, (float)ctx.swapchain_extent.width, (float)ctx.swapchain_extent.height, 0.0f, 1.0f };
    VkRect2D scissor{ {0, 0}, ctx.swapchain_extent };
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    VkBuffer vertexBuffers[] = { vertex_buffer };
    VkDeviceSize offsets[] = { 0 };
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);

    vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);

    vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);

}

} // namespace application